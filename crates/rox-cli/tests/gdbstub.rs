//! `rox -g PORT`: drive the gdb stub with raw RSP packets (no gdb needed).
//!
//! The guest warms a loop up under the default T2 engine, then the test sets a breakpoint in
//! that hot loop, continues, reads registers and memory, single-steps, sets a watchpoint, and
//! runs to the exit.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";

const SOURCE: &str = r#"
#include <stdio.h>
volatile long counter;
__attribute__((noinline)) void tick(long i) { counter = i; }
__attribute__((noinline)) void marker(long round) { __asm__ volatile("" ::: "memory"); }
int main(void) {
    long total = 0;
    for (long round = 0; round < 20; round++) {
        for (long i = 0; i < 20000; i++) { tick(i); total += i; }
        if (round == 10) marker(round);
    }
    printf("total=%ld\n", total);
    return 3;
}
"#;

fn have(tool: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {tool} >/dev/null 2>&1")])
        .status()
        .is_ok_and(|status| status.success())
}

fn build(dir: &Path) -> PathBuf {
    let src = dir.join("hot.c");
    std::fs::write(&src, SOURCE).unwrap();
    let exe = dir.join("hot");
    let output = Command::new(CROSS_CC)
        .args(["-O1", "-g", "-static", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .expect("run cross compiler");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    exe
}

/// Address of a symbol, from the cross nm.
fn symbol(exe: &Path, name: &str) -> u64 {
    let output = Command::new("aarch64-linux-gnu-nm")
        .arg(exe)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() == 3 && parts[2] == name {
            return u64::from_str_radix(parts[0], 16).unwrap();
        }
    }
    panic!("symbol {name} not found");
}

struct Rsp {
    stream: TcpStream,
}

impl Rsp {
    fn connect(port: u16) -> Rsp {
        let deadline = Instant::now() + Duration::from_secs(20);
        loop {
            match TcpStream::connect(("127.0.0.1", port)) {
                Ok(stream) => {
                    stream
                        .set_read_timeout(Some(Duration::from_secs(60)))
                        .unwrap();
                    return Rsp { stream };
                }
                Err(_) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(50))
                }
                Err(error) => panic!("connect: {error}"),
            }
        }
    }

    fn read_byte(&mut self) -> u8 {
        let mut byte = [0u8];
        self.stream.read_exact(&mut byte).expect("read from stub");
        byte[0]
    }

    /// Send a packet, wait for its ack and return the reply payload.
    fn ask(&mut self, body: &str) -> String {
        let sum = body.bytes().fold(0u8, |s, b| s.wrapping_add(b));
        let packet = format!("${body}#{sum:02x}");
        self.stream.write_all(packet.as_bytes()).unwrap();
        assert_eq!(self.read_byte(), b'+', "no ack for {body}");
        self.reply()
    }

    fn reply(&mut self) -> String {
        while self.read_byte() != b'$' {}
        let mut body = Vec::new();
        loop {
            let byte = self.read_byte();
            if byte == b'#' {
                break;
            }
            body.push(byte);
        }
        let _ = (self.read_byte(), self.read_byte());
        self.stream.write_all(b"+").unwrap();
        String::from_utf8_lossy(&body).into_owned()
    }
}

/// Register `n` (64-bit) from a `g` reply.
fn reg(g: &str, n: usize) -> u64 {
    let hex = &g[n * 16..n * 16 + 16];
    let bytes: Vec<u8> = (0..8)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect();
    u64::from_le_bytes(bytes.try_into().unwrap())
}

fn le_hex_u64(hex: &str) -> u64 {
    let bytes: Vec<u8> = (0..8)
        .map(|i| u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap())
        .collect();
    u64::from_le_bytes(bytes.try_into().unwrap())
}

/// Kills the rox process if the test fails before it exits.
struct Guard(Option<std::process::Child>);

impl Drop for Guard {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

#[test]
fn breakpoint_in_a_hot_t2_loop_registers_step_memory_watch_and_exit() {
    if !have(CROSS_CC) || !have("aarch64-linux-gnu-nm") {
        eprintln!("skipping: {CROSS_CC} is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-gdbstub-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let exe = build(&dir);
    let tick = symbol(&exe, "tick");
    let marker = symbol(&exe, "marker");
    let counter = symbol(&exe, "counter");

    let port = free_port();
    let mut guard = Guard(Some(
        Command::new(env!("CARGO_BIN_EXE_rox"))
            .args(["--engine", "t2", "-g", &port.to_string()])
            .arg(&exe)
            .env_remove("ROX_ENGINE")
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    ));
    let mut rsp = Rsp::connect(port);

    let supported = rsp.ask("qSupported:multiprocess+;swbreak+;hwbreak+;xmlRegisters=aarch64");
    assert!(supported.contains("qXfer:features:read+"), "{supported}");
    assert!(rsp.ask("?").starts_with("T05"));
    let xml = rsp.ask("qXfer:features:read:target.xml:0,ffb");
    assert!(
        xml.starts_with('l') && xml.contains("aarch64-core.xml"),
        "{xml}"
    );
    let core = rsp.ask("qXfer:features:read:aarch64-core.xml:0,ffb");
    assert!(
        core.contains("org.gnu.gdb.aarch64.core") && core.contains("\"cpsr\""),
        "{core}"
    );
    let fpu = rsp.ask("qXfer:features:read:aarch64-fpu.xml:0,ffb");
    assert!(fpu.contains("org.gnu.gdb.aarch64.fpu"), "{fpu}");
    let threads = rsp.ask("qfThreadInfo");
    assert!(threads.starts_with('m'), "{threads}");
    assert_eq!(rsp.ask("qsThreadInfo"), "l");
    let auxv = rsp.ask("qXfer:auxv:read::0,1000");
    assert!(auxv.starts_with('l') && auxv.len() > 32, "{auxv}");
    let exec = rsp.ask("qXfer:exec-file:read::0,1000");
    assert!(exec.ends_with("/hot"), "{exec}");
    let g = rsp.ask("g");
    assert_eq!(g.len(), (31 * 8 + 8 + 8 + 4 + 32 * 16 + 4 + 4) * 2);

    // A breakpoint after the loop has run 10 rounds (200k calls: hot and tiered up).
    assert_eq!(rsp.ask(&format!("Z0,{marker:x},4")), "OK");
    let stop = rsp.ask("c");
    assert!(stop.starts_with("T05swbreak"), "{stop}");
    let g = rsp.ask("g");
    assert_eq!(reg(&g, 32), marker, "pc at marker");
    assert_eq!(reg(&g, 0), 10, "x0 = round");
    assert_eq!(rsp.ask(&format!("z0,{marker:x},4")), "OK");

    // Now break inside the hot loop that T2 compiled.
    assert_eq!(rsp.ask(&format!("Z0,{tick:x},4")), "OK");
    let stop = rsp.ask("c");
    assert!(stop.starts_with("T05swbreak"), "{stop}");
    let g = rsp.ask("g");
    assert_eq!(reg(&g, 32), tick);
    let first = reg(&g, 0);
    assert_eq!(first, 0, "the first tick of round 11");
    let stop = rsp.ask("vCont;c");
    assert!(stop.starts_with("T05swbreak"), "{stop}");
    let p0 = rsp.ask("p0");
    assert_eq!(le_hex_u64(&p0), first + 1, "the next call");
    let pc = le_hex_u64(&rsp.ask("p20"));
    assert_eq!(pc, tick);

    // Memory: counter holds the previous call's argument.
    let mem = rsp.ask(&format!("m{counter:x},8"));
    assert_eq!(le_hex_u64(&mem), first, "counter");
    // Code bytes read back unchanged (breakpoints are not written into memory).
    let code = rsp.ask(&format!("m{tick:x},4"));
    assert_eq!(code.len(), 8);
    assert_ne!(code, "000020d4", "no BRK was planted");

    // Single step: one instruction.
    assert_eq!(rsp.ask(&format!("z0,{tick:x},4")), "OK");
    let stop = rsp.ask("s");
    assert!(stop.starts_with("T05"), "{stop}");
    let pc = le_hex_u64(&rsp.ask("p20"));
    assert_eq!(pc, tick + 4, "stepped one instruction");
    let stop = rsp.ask(&format!(
        "vCont;s:{};c",
        threads[1..].split(',').next().unwrap()
    ));
    assert!(stop.starts_with("T05"), "{stop}");
    assert_eq!(le_hex_u64(&rsp.ask("p20")), tick + 8);

    // Register writes go to the stopped thread's state.
    assert_eq!(rsp.ask("P9=efbeadde00000000"), "OK");
    assert_eq!(le_hex_u64(&rsp.ask("p9")), 0xdead_beef);

    // Write watchpoint on counter: the next store stops.
    assert_eq!(rsp.ask(&format!("Z2,{counter:x},8")), "OK");
    let stop = rsp.ask("c");
    assert!(stop.starts_with(&format!("T05watch:{counter:x}")), "{stop}");
    assert_eq!(rsp.ask(&format!("z2,{counter:x},8")), "OK");

    // Hardware breakpoint on marker is never hit again (round 10 is over); run to the exit.
    assert_eq!(rsp.ask(&format!("Z1,{marker:x},4")), "OK");
    let exit = rsp.ask("c");
    assert_eq!(exit, "W03", "exit status 3");
    let output = guard.0.take().unwrap().wait_with_output().unwrap();
    assert_eq!(output.status.code(), Some(3));
    assert_eq!(
        String::from_utf8_lossy(&output.stdout),
        "total=3999800000\n"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_fault_stops_in_the_debugger_and_kill_ends_the_program() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-gdbstub-fault-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("fault.c");
    std::fs::write(
        &src,
        "int main(void) { *(volatile int *)16 = 1; return 0; }\n",
    )
    .unwrap();
    let exe = dir.join("fault");
    let output = Command::new(CROSS_CC)
        .args(["-O1", "-static", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .unwrap();
    assert!(output.status.success());
    let port = free_port();
    let mut guard = Guard(Some(
        Command::new(env!("CARGO_BIN_EXE_rox"))
            .args(["--engine", "t1", "--gdb", &format!("127.0.0.1:{port}")])
            .arg(&exe)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    ));
    let mut rsp = Rsp::connect(port);
    assert!(rsp.ask("?").starts_with("T05"));
    // SIGSEGV is GDB signal 11.
    let stop = rsp.ask("c");
    assert!(stop.starts_with("T0b"), "{stop}");
    // Deliver it: the program dies by SIGSEGV.
    let exit = rsp.ask("C0b");
    assert_eq!(exit, "X0b", "{exit}");
    let status = guard.0.take().unwrap().wait().unwrap();
    assert_eq!(status.code(), Some(128 + 11));
    let _ = std::fs::remove_dir_all(&dir);
}

const THREADED_SOURCE: &str = r#"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
atomic_long spins;
atomic_int started, release;
__attribute__((noinline)) void marker(void) { __asm__ volatile("" ::: "memory"); }
static void *worker(void *arg) {
    atomic_fetch_add(&started, 1);
    while (!atomic_load(&release)) atomic_fetch_add(&spins, 1);
    return arg;
}
int main(void) {
    pthread_t threads[3];
    for (long i = 0; i < 3; i++) pthread_create(&threads[i], NULL, worker, (void *)i);
    while (atomic_load(&started) < 3) sched_yield();
    marker();
    atomic_store(&release, 1);
    long sum = 0;
    for (int i = 0; i < 3; i++) { void *r; pthread_join(threads[i], &r); sum += (long)r; }
    printf("joined=%ld spun=%d\n", sum, atomic_load(&spins) > 0);
    return 4;
}
"#;

/// A multi-threaded guest under `--threads=parallel` with a debugger attached (M5): the
/// thread list names every thread, a breakpoint stops all of them (a counter the workers
/// spin on stands still while stopped), each thread's registers can be read, and a continue
/// resumes them all so the program runs to its exit. A debugger selects the cooperative
/// scheduler, which is what makes the stop a stop of every thread.
#[test]
fn a_threaded_guest_lists_stops_and_resumes_every_thread() {
    if !have(CROSS_CC) {
        eprintln!("skipping: {CROSS_CC} is missing");
        return;
    }
    let dir = std::env::temp_dir().join(format!("rox-gdbstub-threads-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("threads.c");
    std::fs::write(&src, THREADED_SOURCE).unwrap();
    let exe = dir.join("threads");
    let output = Command::new(CROSS_CC)
        .args(["-O1", "-g", "-static", "-pthread", "-o"])
        .arg(&exe)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let marker = symbol(&exe, "marker");
    let spins = symbol(&exe, "spins");
    for engine in ["t1", "t2"] {
        let port = free_port();
        let mut guard = Guard(Some(
            Command::new(env!("CARGO_BIN_EXE_rox"))
                .args(["--engine", engine, "--threads=parallel"])
                .args(["--gdb", &format!("127.0.0.1:{port}")])
                .arg(&exe)
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        ));
        let mut rsp = Rsp::connect(port);
        assert!(rsp.ask("?").starts_with("T05"));
        assert_eq!(rsp.ask(&format!("Z0,{marker:x},4")), "OK");
        let stop = rsp.ask("c");
        assert!(stop.starts_with("T05"), "{engine}: {stop}");
        let listed = rsp.ask("qfThreadInfo");
        let tids: Vec<&str> = listed[1..].split(',').collect();
        assert_eq!(tids.len(), 4, "{engine}: {listed}");
        assert_eq!(rsp.ask("qsThreadInfo"), "l");
        let mut pcs = Vec::new();
        for tid in &tids {
            assert_eq!(rsp.ask(&format!("T{tid}")), "OK");
            assert_eq!(rsp.ask(&format!("Hg{tid}")), "OK");
            pcs.push(reg(&rsp.ask("g"), 32));
        }
        assert!(pcs.contains(&marker), "{engine}: {pcs:x?}");
        assert!(pcs.iter().all(|&pc| pc != 0), "{engine}: {pcs:x?}");
        // Every thread is stopped: the workers' counter does not move.
        let before = rsp.ask(&format!("m{spins:x},8"));
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(rsp.ask(&format!("m{spins:x},8")), before, "{engine}");
        assert_eq!(rsp.ask(&format!("z0,{marker:x},4")), "OK");
        assert_eq!(rsp.ask("c"), "W04", "{engine}");
        let output = guard.0.take().unwrap().wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(4));
        assert_eq!(String::from_utf8_lossy(&output.stdout), "joined=3 spun=1\n");
    }
    let _ = std::fs::remove_dir_all(&dir);
}
