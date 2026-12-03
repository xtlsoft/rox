//! Real-workload differential test and code-density profile: CoreMark under T1 and T0.
//!
//! The synthetic blocks in the other test files pin individual templates; this file runs the
//! vendored CoreMark guest (built by cargo xtask coremark) on both tiers from the same entry
//! state and compares the architectural state, the whole guest image and the captured output.
//! It is the only test that measures what the template set costs on real compiled code:
//!
//! * with ROX_T1_PROFILE=1 it prints [rox_t1::BlockProfile] records (guest PC, host entry, bytes
//!   and one span per guest instruction) plus [rox_t1::T1Stats], for attributing host
//!   instructions and code size to templates;
//! * otherwise it stays quiet and just checks T1 against T0.
//!
//! The guest is a static ELF: the loader here parses the program headers itself and maps them
//! into a [rox_mem::HostSpace], which is the identity mapping T1-generated code needs. Only the
//! three syscalls this port makes are emulated, and clock_gettime is deterministic, so the two
//! runs are comparable without depending on the host clock.
//!
//! The guest image is read from target/guests/coremark; if the fixture is missing the test
//! skips, because it cannot be built from inside this crate.

use std::collections::HashMap;

use rox_a64::Persona;
use rox_asm::Reg as HostReg;
use rox_interp::{Trap, step};
use rox_mem::{AddressSpace, HostSpace, Memory, Perms, VmaKind};
use rox_state::CpuState;
use rox_t1::{BlockExit, RegisterMap, T1, T1Config, TranslatedBlock};

/// Guest address of the CoreMark fixture's load base (the first PT_LOAD's p_vaddr).
const LOAD_BASE: u64 = 0x40_0000;
/// Guest size of the loaded image plus its bss, page rounded.
const IMAGE_SIZE: u64 = 0x4_0000;
/// Size of the synthetic stack.
const STACK_SIZE: u64 = 0x1_0000;
/// Top of the synthetic stack (inside the reserved guest zone, above the code cache).
const STACK_TOP: u64 = 0x7fff_0000_0000;
/// Guest steps the run may execute before the test declares it hung.
///
/// The 400-iteration steady-state guest needs more than 20M block dispatches in count mode
/// (every block returns to the dispatcher), so the budget is generous; no test relies on it
/// firing, and a hung guest still stops.
const STEP_BUDGET: u64 = 200_000_000;
/// FNV-1a offset basis for the guest-image hash.
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

fn fixture_path() -> std::path::PathBuf {
    // ROX_T1_GUEST selects another built fixture for the profile runs (for example
    // target/guests/coremark100, which isolates steady state); the default is the gate guest.
    if let Some(path) = std::env::var_os("ROX_T1_GUEST") {
        return std::path::PathBuf::from(path);
    }
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/coremark")
}

/// The one thing this test needs from an ELF64 header: where to put the PT_LOAD contents.
struct Elf {
    entry: u64,
    segments: Vec<(u64, Vec<u8>, u64)>,
}

impl Elf {
    fn parse(bytes: &[u8]) -> Elf {
        assert_eq!(&bytes[0..4], b"\x7fELF", "not an ELF file");
        assert_eq!(bytes[4], 2, "not a 64-bit ELF file");
        assert_eq!(bytes[5], 1, "not a little-endian ELF file");
        let entry = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap()) as usize;
        let phentsize = u16::from_le_bytes(bytes[54..56].try_into().unwrap()) as usize;
        let phnum = u16::from_le_bytes(bytes[56..58].try_into().unwrap()) as usize;
        let mut segments = Vec::new();
        for index in 0..phnum {
            let at = phoff + index * phentsize;
            let p_type = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
            if p_type != 1 {
                // PT_LOAD only; notes and GNU_STACK carry no guest-visible bytes.
                continue;
            }
            let offset = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap()) as usize;
            let vaddr = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap());
            let filesz = u64::from_le_bytes(bytes[at + 32..at + 40].try_into().unwrap()) as usize;
            let memsz = u64::from_le_bytes(bytes[at + 40..at + 48].try_into().unwrap());
            let data = bytes[offset..offset + filesz].to_vec();
            segments.push((vaddr, data, memsz));
        }
        Elf { entry, segments }
    }
}

/// The three syscalls the freestanding CoreMark port makes, with a deterministic clock.
///
/// The same handler runs for both tiers, so the captured output and the final guest state are
/// comparable even though the real clock is not deterministic.
#[derive(Default)]
struct Syscalls {
    /// Captured write bytes.
    output: Vec<u8>,
    /// Clock reads, used to synthesise a monotonically increasing timestamp.
    ticks: i64,
    /// Guest exit code once exit/exit_group has been seen.
    exit: Option<i64>,
}

impl Syscalls {
    /// Emulate the syscall whose number is in x8. Returns true when the guest exited.
    fn dispatch(&mut self, state: &mut CpuState, mem: &mut impl Memory) -> bool {
        let nr = state.x[8];
        let result: i64 = match nr {
            // write(fd, buf, len)
            64 => {
                let fd = state.x[0] as i32;
                let buf = state.x[1];
                let len = state.x[2] as usize;
                let mut bytes = vec![0u8; len];
                if mem.read(buf, &mut bytes).is_err() {
                    -14
                } else {
                    if fd == 1 || fd == 2 {
                        self.output.extend_from_slice(&bytes);
                    }
                    len as i64
                }
            }
            // clock_gettime(clockid, timespec *)
            113 => {
                self.ticks += 1;
                let sec = self.ticks / 1000;
                let nsec = (self.ticks % 1000) * 1_000_000;
                let at = state.x[1];
                let mut bytes = [0u8; 16];
                bytes[0..8].copy_from_slice(&sec.to_le_bytes());
                bytes[8..16].copy_from_slice(&nsec.to_le_bytes());
                if mem.write(at, &bytes).is_err() {
                    -14
                } else {
                    0
                }
            }
            // exit(status) / exit_group(status)
            93 | 94 => {
                self.exit = Some(state.x[0] as i64);
                return true;
            }
            // Everything else is ENOSYS; CoreMark does not use anything else.
            _ => -38,
        };
        state.x[0] = result as u64;
        false
    }
}

/// Map the fixture and its stack into a fresh identity-mapped guest space.
fn load_image() -> (HostSpace, CpuState) {
    load_image_from(&fixture_path())
}

/// Map the given guest image and its stack into a fresh identity-mapped guest space.
fn load_image_from(path: &std::path::Path) -> (HostSpace, CpuState) {
    let bytes = std::fs::read(path).expect("read the CoreMark fixture");
    let elf = Elf::parse(&bytes);
    let mut mem = HostSpace::with_regions(&[
        (LOAD_BASE, LOAD_BASE + IMAGE_SIZE),
        (STACK_TOP - STACK_SIZE, STACK_TOP),
    ]);
    for (vaddr, data, memsz) in &elf.segments {
        let start = vaddr & !0xfff;
        let end = (vaddr + memsz + 0xfff) & !0xfff;
        // RWX: the image is read for instruction fetch and written by the guest (its data),
        // and T1-generated code never executes guest bytes as host code.
        mem.map_fixed_kind(start, end - start, Perms::RWX, VmaKind::Image)
            .expect("map a PT_LOAD segment");
        mem.write(*vaddr, data).expect("copy a PT_LOAD segment");
    }
    mem.map_fixed_kind(
        STACK_TOP - STACK_SIZE,
        STACK_SIZE,
        Perms::RW,
        VmaKind::Stack,
    )
    .expect("map the synthetic stack");

    let mut state = CpuState::new();
    state.pc = elf.entry;
    let sp = STACK_TOP - 0x100;
    state.sp = sp;
    // argc = 1, argv[0] = NULL, argv[1] = NULL: the port ignores its arguments.
    let mut stack = [0u8; 32];
    stack[0..8].copy_from_slice(&1u64.to_le_bytes());
    mem.write(sp, &stack).expect("write the initial stack");
    (mem, state)
}

/// The architectural state and full guest image, for the tier comparison.
struct Snapshot {
    x: [u64; 31],
    sp: u64,
    pc: u64,
    nzcv: u32,
    code: u64,
    memory: u64,
    output: Vec<u8>,
    /// Dispatcher steps (executed blocks plus T0 fallback instructions) the run used.
    steps: u64,
}

/// FNV-1a over a byte slice, so a divergence anywhere in the image fails the test.
fn hash(bytes: &[u8], seed: u64) -> u64 {
    let mut value = seed;
    for &byte in bytes {
        value ^= u64::from(byte);
        value = value.wrapping_mul(0x100_0000_01b3);
    }
    value
}

fn snapshot(state: &CpuState, mem: &HostSpace, output: &[u8], code: i64) -> Snapshot {
    let mut memory = FNV_BASIS;
    for vma in mem.vmas() {
        let mut at = vma.start;
        while at < vma.end {
            let mut page = [0u8; 4096];
            if mem.read(at, &mut page).is_ok() {
                memory = hash(&page, memory);
            }
            at += 4096;
        }
    }
    Snapshot {
        x: state.x,
        sp: state.sp,
        pc: state.pc,
        nzcv: state.nzcv,
        code: code as u64,
        memory,
        output: output.to_vec(),
        steps: 0,
    }
}

/// Step one instruction on T0, dispatching the one syscall the guest uses.
fn run_one_t0(
    state: &mut CpuState,
    mem: &mut HostSpace,
    syscalls: &mut Syscalls,
    persona: Persona,
) {
    match rox_interp::step_with(state, mem, &persona) {
        Ok(()) => {}
        Err(Trap::Syscall { .. }) => {
            if !syscalls.dispatch(state, mem) {
                state.pc = state.pc.wrapping_add(4);
            }
        }
        Err(trap) => panic!("T0 trap at {:#x}: {trap:?}", state.pc),
    }
}

/// Run the guest on T1 (with T0 fallback) or on T0, returning a snapshot, the JIT for T1 and
/// the per-guest-PC block execution counts.
///
/// `count` runs T1 with chaining, call pairing and indirect dispatch off, so every guest block
/// goes through the dispatcher once and the per-block execution counts are observable. The
/// template bodies are identical; only the exit sequences differ, which is exactly the part the
/// counts do not need.
fn run(use_t1: bool, profile: bool, count: bool) -> (Snapshot, Option<T1>, HashMap<u64, u64>) {
    let (mut mem, mut state) = load_image();
    let persona = Persona::baseline();
    let mut syscalls = Syscalls::default();
    let mut jit = None;
    let mut steps = 0u64;
    let mut execs: HashMap<u64, u64> = HashMap::new();
    if use_t1 {
        let mut cache = rox_cache::Cache::new(4 << 20).expect("code cache");
        let mut config = if count {
            T1Config {
                chain: false,
                call_pairing: false,
                indirect_dispatch: false,
                ..T1Config::default()
            }
        } else {
            T1Config::default()
        };
        // Map selector for the register-pressure A/B: the same binary and workload with only
        // the home set changed.
        match std::env::var("ROX_T1_MAP").as_deref() {
            Ok("base") => config.register_map = map_with(&[]),
            Ok("x19") => config.register_map = map_with(&[(19, HostReg::R8)]),
            Ok("x19+x20") => {
                config.register_map = map_with(&[(19, HostReg::R8), (20, HostReg::R9)]);
            }
            Ok(_) | Err(_) => {}
        }
        // A/B knob for the translation-time measurement: the same binary with the decoded-block
        // cache's kill switch on, everything else identical.
        if std::env::var_os("ROX_T1_NO_DECODE_CACHE").is_some() {
            config.decode_cache = false;
        }
        // The same A/B knob for the block-local value cache, which is off by default: identical
        // binary, one option flipped, so the code layout and the translation order stay
        // comparable.
        if std::env::var_os("ROX_T1_VALUE_CACHE").is_some() {
            config.value_cache = true;
        }
        // The flag-save coalescing kill switch: one pushfq/popfq pair per clobbering op.
        if std::env::var_os("ROX_T1_NO_COALESCE_FLAG_SAVES").is_some() {
            config.coalesce_flag_saves = false;
        }
        // The lahf/sahf save kill switch: keep the exact pushfq/popfq pair.
        if std::env::var_os("ROX_T1_NO_LAHF_SAVES").is_some() {
            config.lahf_flag_saves = false;
        }
        // The cross-block flag-liveness memo kill switch: re-query every successor.
        if std::env::var_os("ROX_T1_NO_CACHE_FLAG_LIVENESS").is_some() {
            config.cache_flag_liveness = false;
        }
        // The compact-exit kill switch: the pre-change cold exit sequence.
        if std::env::var_os("ROX_T1_NO_COMPACT_EXITS").is_some() {
            config.compact_exits = false;
        }
        // The pre-encoded home sequence kill switch: encode the prologue/epilogue per block.
        if std::env::var_os("ROX_T1_NO_PRECOMPUTE_HOMES").is_some() {
            config.precompute_home_sequences = false;
        }
        // The shared home sequence kill switch: the per-block prologue and epilogue return.
        if std::env::var_os("ROX_T1_NO_SHARED_HOMES").is_some() {
            config.shared_home_sequences = false;
        }
        // The shared exit stub kill switch: every exit carries its own cold half again.
        if std::env::var_os("ROX_T1_NO_SHARED_EXIT_STUBS").is_some() {
            config.shared_exit_stubs = false;
        }
        // The cold-stub pool is opt-in (measured as a small gate loss): this turns it on for a
        // profile or a density run.
        if std::env::var_os("ROX_T1_STUB_POOL").is_some() {
            config.stub_pool = true;
        }
        // The unsupported-instruction split kill switch: refuse the whole block again.
        if std::env::var_os("ROX_T1_NO_SPLIT_UNSUPPORTED").is_some() {
            config.split_at_unsupported = false;
        }
        // The template-shape kill switch: the same binary emits the pre-change templates.
        if std::env::var_os("ROX_T1_NO_TEMPLATE_SHAPES").is_some() {
            config.template_shapes = false;
        }
        // The per-bit pack-mask kill switch: every exit packs all four bits again.
        if std::env::var_os("ROX_T1_NO_PACK_MASKS").is_some() {
            config.pack_masks = false;
        }
        // Opt-in caller-continuation liveness, so the differential COREMARK run covers the
        // feature and not only the A/B benchmark.
        if std::env::var_os("ROX_T1_NO_CALL_SITE_FLAGS").is_some() {
            config.call_site_flags = false;
        }
        if std::env::var_os("ROX_T1_CALL_SITE_FLAGS").is_some() {
            config.call_site_flags = true;
        }
        if std::env::var_os("ROX_T1_CALLER_FLAGS").is_some() {
            config.caller_flags = true;
        }
        let mut translator = T1::new(config);
        if profile {
            translator.enable_profile();
        }
        let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
        let mut compile_ns = 0u64;
        let mut t0_fallback_ns = 0u64;
        let mut t0_fallback_steps = 0u64;
        // Control-flow edges between guest blocks, for the pack/arm accounting: in count mode
        // (chaining off) every executed block returns to the dispatcher, so each transition is
        // visible. Chained runs hide the intra-chain transitions, so the counts are only
        // meaningful with ROX_T1_COUNT.
        let edges_wanted = std::env::var_os("ROX_T1_EDGES").is_some();
        let mut edges: HashMap<(u64, u64), u64> = HashMap::new();
        let mut previous: Option<u64> = None;
        while steps < STEP_BUDGET && syscalls.exit.is_none() {
            steps += 1;
            let pc = state.pc;
            let block = match blocks.get(&pc) {
                Some(block) => *block,
                None => {
                    let started = std::time::Instant::now();
                    let compiled = translator.compile(&mut cache, &state, &mem, pc, persona);
                    compile_ns += started.elapsed().as_nanos() as u64;
                    match compiled {
                        Ok(block) => {
                            blocks.insert(pc, block);
                            block
                        }
                        Err(rox_t1::T1Error::Unsupported { .. }) => {
                            // The T0 fallback is outside the translated code: time it, so a
                            // profile can tell whether the remaining refused instructions are
                            // worth a template.
                            let started = std::time::Instant::now();
                            run_one_t0(&mut state, &mut mem, &mut syscalls, persona);
                            t0_fallback_ns += started.elapsed().as_nanos() as u64;
                            t0_fallback_steps += 1;
                            continue;
                        }
                        Err(error) => panic!("T1 compile at {pc:#x}: {error}"),
                    }
                }
            };
            *execs.entry(pc).or_default() += 1;
            match translator.run_block(&block, &mut state) {
                Ok(BlockExit::NextPc(_)) => {}
                Ok(BlockExit::Syscall { .. }) => {
                    if !syscalls.dispatch(&mut state, &mut mem) {
                        // The block left pc on the SVC, like T0.
                        state.pc = state.pc.wrapping_add(4);
                    }
                }
                Ok(BlockExit::Stop { .. }) => break,
                Err(error) => panic!("T1 run at {pc:#x}: {error}"),
            }
            if edges_wanted {
                let next = state.pc;
                if let Some(from) = previous {
                    *edges.entry((from, next)).or_default() += 1;
                }
                previous = Some(next);
            }
        }
        if edges_wanted {
            use std::io::Write;
            let mut out = std::io::BufWriter::new(std::io::stdout());
            writeln!(out, "EDGES-BEGIN").unwrap();
            let mut rows: Vec<_> = edges.iter().collect();
            rows.sort_by_key(|((from, to), _)| (*from, *to));
            for ((from, to), count) in rows {
                writeln!(out, "edge {from:#x} {to:#x} {count}").unwrap();
            }
            writeln!(out, "EDGES-END").unwrap();
        }
        if std::env::var_os("ROX_T1_DUMP").is_some() {
            let used = cache.used();
            let bytes = cache.bytes_rw(0, used).expect("read the code cache");
            let dump = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/t1-coremark.bin");
            std::fs::write(&dump, bytes).expect("write the code dump");
            eprintln!("code dump: {used} bytes, rx base {:#x}", cache.rx_addr());
        }
        if profile {
            eprintln!(
                "translate: {:.2} ms over {} blocks; t0 fallback: {:.3} ms over {} steps",
                compile_ns as f64 / 1e6,
                blocks.len(),
                t0_fallback_ns as f64 / 1e6,
                t0_fallback_steps
            );
        }
        if count {
            use std::io::Write;
            let mut out = std::io::BufWriter::new(std::io::stdout());
            writeln!(out, "EXECS-BEGIN").unwrap();
            let mut rows: Vec<_> = execs.iter().collect();
            rows.sort_by_key(|(pc, _)| **pc);
            for (pc, count) in rows {
                writeln!(out, "exec {pc:#x} {count}").unwrap();
            }
            writeln!(out, "EXECS-END").unwrap();
        }
        jit = Some(translator);
    } else {
        while steps < STEP_BUDGET && syscalls.exit.is_none() {
            steps += 1;
            match step(&mut state, &mut mem) {
                Ok(()) => {}
                Err(Trap::Syscall { .. }) => {
                    if !syscalls.dispatch(&mut state, &mut mem) {
                        state.pc = state.pc.wrapping_add(4);
                    }
                }
                Err(trap) => panic!("T0 trap at {:#x}: {trap:?}", state.pc),
            }
        }
    }
    assert!(steps < STEP_BUDGET, "CoreMark hung (tier use_t1={use_t1})");
    let mut snap = snapshot(&state, &mem, &syscalls.output, syscalls.exit.unwrap_or(0));
    snap.steps = steps;
    (snap, jit, execs)
}

/// T1-only profile run of an arbitrary built fixture (`ROX_T1_GUEST`).
///
/// The differential test runs the 20-iteration gate guest and checks T0 as well; a
/// steady-state profile (100 or 400 iterations) is far past the T0 step budget, so this
/// entry point executes T1 alone with `ROX_T1_COUNT`/`ROX_T1_PROFILE` and the same output
/// check to prove the measured run is not a broken one. Run it with `--ignored --nocapture`:
///
/// `ROX_T1_COUNT=1 ROX_T1_PROFILE=1 ROX_T1_DUMP=1 ROX_T1_GUEST=$PWD/target/guests/coremark100
///  cargo test -p rox-t1 --test coremark -- --ignored --nocapture profile_guest_run`
#[test]
#[ignore]
fn profile_guest_run() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let count = std::env::var_os("ROX_T1_COUNT").is_some();
    let (snap, jit, _execs) = run(true, true, count);
    let output = String::from_utf8_lossy(&snap.output);
    assert!(
        output.contains("crcfinal"),
        "the guest must print its CRC line, got:\n{output}"
    );
    // The gate guest checks the pinned final CRC; a steady-state guest (100 or 400 iterations)
    // has a different final CRC by construction, so only the shape is required there.
    if std::env::var_os("ROX_T1_GUEST").is_none() {
        assert!(
            output.contains("crcfinal      : 0x4983"),
            "the guest must print the expected CRC line, got:\n{output}"
        );
    }
    let jit = jit.expect("a T1 run returns the JIT");
    eprintln!("stats: {:?}", jit.stats());
    eprintln!("chain: {:?}", jit.chain_stats());
    eprintln!("decode cache: {:?}", jit.decode_cache_stats());
    eprintln!("indirect: {:?}", jit.indirect_stats());
    use std::io::Write;
    let mut out = std::io::BufWriter::new(std::io::stdout());
    writeln!(out, "PROFILE-BEGIN").unwrap();
    for block in jit.profile() {
        writeln!(
            out,
            "block {:#x} entry {:#x} body {} bytes {} template {} prologue {} exit {} stub {} flag {} align {} epilogue {}",
            block.guest_pc,
            block.entry,
            block.body_offset,
            block.host_bytes,
            block.template_bytes(),
            block.prologue_bytes,
            block.exit_bytes,
            block.stub_bytes,
            block.flag_bytes,
            block.align_bytes,
            block.epilogue_bytes
        )
        .unwrap();
        for span in &block.insts {
            writeln!(
                out,
                "span {:#x} {:#x} {} {} {}",
                span.guest_pc,
                u64::from(block.entry) + u64::from(span.start),
                span.start,
                span.end,
                span.op
            )
            .unwrap();
        }
        // The pack profile: which bits this block needs at entry and which it packs for each
        // direct exit. Joined with the execution counts (ROX_T1_COUNT) and the edge list
        // (ROX_T1_EDGES), this attributes every pack to its successor.
        writeln!(
            out,
            "flag need {:#x} {:#06b}",
            block.guest_pc, block.need_in
        )
        .unwrap();
        for exit in &block.exits {
            writeln!(
                out,
                "flag exit {:#x} {:#x} {:#06b}{}",
                block.guest_pc,
                exit.guest_pc,
                exit.mask,
                if exit.caller_live {
                    " caller-live"
                } else if exit.dynamic {
                    " ctx-gated"
                } else {
                    ""
                }
            )
            .unwrap();
        }
    }
    writeln!(out, "PROFILE-END").unwrap();
}

#[test]
fn coremark_matches_t0_on_state_memory_and_output() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let profile = std::env::var_os("ROX_T1_PROFILE").is_some();
    let count = std::env::var_os("ROX_T1_COUNT").is_some();
    let t0_start = std::time::Instant::now();
    let (t0, _, _) = run(false, false, false);
    let t0_ms = t0_start.elapsed().as_secs_f64() * 1e3;
    let t1_start = std::time::Instant::now();
    let (t1, jit, _) = run(true, profile, count);
    let t1_ms = t1_start.elapsed().as_secs_f64() * 1e3;
    if profile {
        eprintln!(
            "runs: t0 {t0_ms:.1} ms / {} steps, t1 {t1_ms:.1} ms / {} steps",
            t0.steps, t1.steps
        );
    }
    assert_eq!(
        t1.output, t0.output,
        "T1 and T0 must produce the same guest output"
    );
    assert_eq!(t1.code, t0.code, "T1 and T0 must exit with the same code");
    assert_eq!(t1.x, t0.x, "register file differs from T0");
    assert_eq!(t1.sp, t0.sp, "SP differs from T0");
    assert_eq!(t1.pc, t0.pc, "PC differs from T0");
    assert_eq!(t1.nzcv, t0.nzcv, "NZCV differs from T0");
    assert_eq!(t1.memory, t0.memory, "guest memory image differs from T0");
    assert!(
        String::from_utf8_lossy(&t1.output).contains("crcfinal      : 0x4983"),
        "the guest must print the expected CRC line, got:\n{}",
        String::from_utf8_lossy(&t1.output)
    );
    if let Some(jit) = jit.as_ref()
        && !count
        && default_codegen()
    {
        // The density gate: one out-of-line prologue/epilogue and one shared cold exit per exit
        // kind instead of ~460 inline copies each. The pool (opt-in) has its own gate in
        // `bench_stub_pool_ab`; a pooled profile asserts it here as well.
        let stats = jit.stats();
        if stats.pool_entries == 0 {
            // 46 kB since SMULL/UMADDL translate natively: the blocks that used to stop
            // before them (and the T0 steps after them) are now part of the corpus. 47 kB since
            // guest-memory fault recovery: about 1.6 kB of cold recovery stubs (placed after
            // the exits) for the sites whose state needs work before the epilogue; most of the
            // ~640 sites resume in the epilogue itself and cost no bytes.
            assert!(
                stats.code_bytes < 47_000,
                "the shared sequences must keep the corpus under 47 kB, got {} bytes",
                stats.code_bytes
            );
            assert!(
                stats.exit_bytes < 20_000,
                "the exit paths must stay under 20 kB, got {} bytes",
                stats.exit_bytes
            );
            assert!(
                stats.stub_bytes < 9_000,
                "the cold exit stubs must stay shared, got {} bytes",
                stats.stub_bytes
            );
        } else {
            assert!(
                stats.code_bytes + stats.pool_bytes < 40_000,
                "the pool must keep the corpus under 40 kB including the entries, got {} + {} bytes",
                stats.code_bytes,
                stats.pool_bytes
            );
            assert!(
                stats.exit_bytes < 12_000,
                "the pooled exit paths must stay under 12 kB, got {} bytes",
                stats.exit_bytes
            );
            assert!(
                stats.stub_bytes < 1_000,
                "the pooled sites must not carry a cold half, got {} bytes",
                stats.stub_bytes
            );
            assert!(
                stats.pool_sites > stats.pool_entries,
                "some exit PCs must be shared by several sites ({} sites, {} entries)",
                stats.pool_sites,
                stats.pool_entries
            );
        }
        assert!(
            stats.prologue_bytes == 5 * stats.blocks,
            "a root entry is one five-byte call, got {} bytes over {} blocks",
            stats.prologue_bytes,
            stats.blocks
        );
    }
    if let (true, Some(jit)) = (profile, jit.as_ref()) {
        let stats = jit.stats();
        eprintln!("stats: {stats:?}");
        eprintln!("decode cache: {:?}", jit.decode_cache_stats());
        let mut by_op: HashMap<&'static str, (u64, u64)> = HashMap::new();
        for block in jit.profile() {
            for span in &block.insts {
                let entry = by_op.entry(span.op).or_default();
                entry.0 += 1;
                entry.1 += u64::from(span.bytes());
            }
        }
        let mut rows: Vec<_> = by_op.into_iter().collect();
        rows.sort_by_key(|(_, (_, bytes))| std::cmp::Reverse(*bytes));
        for (op, (sites, bytes)) in rows {
            eprintln!("op\t{op}\tsites={sites}\tbytes={bytes}");
        }
        use std::io::Write;
        let mut out = std::io::BufWriter::new(std::io::stdout());
        writeln!(out, "PROFILE-BEGIN").unwrap();
        for block in jit.profile() {
            writeln!(
                out,
                "block {:#x} entry {:#x} body {} bytes {} template {} exit {}",
                block.guest_pc,
                block.entry,
                block.body_offset,
                block.host_bytes,
                block.template_bytes(),
                block.exit_bytes
            )
            .unwrap();
            for span in &block.insts {
                writeln!(
                    out,
                    "span {:#x} {:#x} {} {} {}",
                    span.guest_pc,
                    u64::from(block.entry) + u64::from(span.start),
                    span.start,
                    span.end,
                    span.op
                )
                .unwrap();
            }
        }
        writeln!(out, "PROFILE-END").unwrap();
    }
}

/// Whether the environment leaves the default code generator in place.
///
/// The density gate below only makes sense for the shipped template set: the profiling and A/B
/// knobs deliberately generate different (often larger) code.
fn default_codegen() -> bool {
    [
        "ROX_T1_MAP",
        "ROX_T1_VALUE_CACHE",
        "ROX_T1_NO_COALESCE_FLAG_SAVES",
        "ROX_T1_NO_LAHF_SAVES",
        "ROX_T1_NO_CACHE_FLAG_LIVENESS",
        "ROX_T1_NO_COMPACT_EXITS",
        "ROX_T1_NO_PRECOMPUTE_HOMES",
        "ROX_T1_NO_SPLIT_UNSUPPORTED",
        "ROX_T1_NO_TEMPLATE_SHAPES",
        "ROX_T1_NO_PACK_MASKS",
        "ROX_T1_CALL_SITE_FLAGS",
        "ROX_T1_NO_CALL_SITE_FLAGS",
        "ROX_T1_CALLER_FLAGS",
        "ROX_T1_NO_SHARED_HOMES",
        "ROX_T1_NO_SHARED_EXIT_STUBS",
        "ROX_T1_STUB_POOL",
    ]
    .iter()
    .all(|name| std::env::var_os(name).is_none())
}

/// One timed T1 run of the whole guest, for the value-cache A/B.
///
/// Loads the image, translates on demand from a fresh code cache and executes the guest to its
/// exit. Returns (total ms, translation ms, [rox_t1::T1Stats], executed blocks) and checks both
/// the exit status and the CRC line, so a broken run cannot be measured.
fn timed_run(guest: &std::path::Path, config: T1Config) -> (f64, f64, rox_t1::T1Stats, u64) {
    let (mut mem, mut state) = load_image_from(guest);
    let persona = Persona::baseline();
    let mut syscalls = Syscalls::default();
    // ROX_T1_BENCH_BASE pins the executable base so an A/B of two code layouts does not also
    // change which cache sets and TLB entries the hot loop maps onto. The default lets the
    // cache choose, like the dispatcher does.
    let cache_result = match std::env::var("ROX_T1_BENCH_BASE") {
        Ok(base) => rox_cache::Cache::new_at(base.parse().expect("bench base"), 4 << 20),
        Err(_) => rox_cache::Cache::new(4 << 20),
    };
    let mut cache = cache_result.expect("code cache");
    let mut translator = T1::new(config);
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut compile_ns = 0u64;
    let mut executed = 0u64;
    let mut steps = 0u64;
    let started = std::time::Instant::now();
    while steps < STEP_BUDGET && syscalls.exit.is_none() {
        steps += 1;
        executed += 1;
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => {
                let compile_started = std::time::Instant::now();
                let compiled = translator.compile(&mut cache, &state, &mem, pc, persona);
                compile_ns += compile_started.elapsed().as_nanos() as u64;
                match compiled {
                    Ok(block) => {
                        blocks.insert(pc, block);
                        block
                    }
                    Err(rox_t1::T1Error::Unsupported { .. }) => {
                        run_one_t0(&mut state, &mut mem, &mut syscalls, persona);
                        continue;
                    }
                    Err(error) => panic!("T1 compile at {pc:#x}: {error}"),
                }
            }
        };
        match translator.run_block(&block, &mut state) {
            Ok(BlockExit::NextPc(_)) => {}
            Ok(BlockExit::Syscall { .. }) => {
                if !syscalls.dispatch(&mut state, &mut mem) {
                    state.pc = state.pc.wrapping_add(4);
                }
            }
            Ok(BlockExit::Stop { .. }) => break,
            Err(error) => panic!("T1 run at {pc:#x}: {error}"),
        }
    }
    let total_ms = started.elapsed().as_secs_f64() * 1e3;
    assert_eq!(syscalls.exit, Some(0), "the guest must exit 0");
    assert!(
        String::from_utf8_lossy(&syscalls.output).contains("crcfinal"),
        "the guest must print its CRC lines"
    );
    (
        total_ms,
        compile_ns as f64 / 1e6,
        translator.stats(),
        executed,
    )
}

/// Interleaved A/B of the block-local value cache in one binary.
///
/// Run with "cargo test -p rox-t1 --test coremark -- --ignored --nocapture" (after
/// "cargo xtask coremark"). The two configurations alternate on the same host in the same
/// process, so a change in machine load affects both, and the medians are the numbers to trust.
/// [rox_t1::T1Stats] and the executed-block count show that the two runs did the same work.
#[test]
#[ignore]
fn bench_value_cache_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    // ROX_T1_BENCH_GUEST=n selects another built fixture (for example target/guests/coremark400,
    // which amplifies steady state against the fixed process cost of the 20-iteration gate).
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(
            &guest,
            T1Config {
                value_cache: true,
                ..T1Config::default()
            },
        ));
        off.push(timed_run(&guest, T1Config::default()));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let fastest = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        runs.iter().map(|run| run.0).fold(f64::INFINITY, f64::min)
    };
    let (on_min, off_min) = (fastest(&on), fastest(&off));
    let (_, _, on_stats, on_blocks) = *on.last().expect("a run");
    let (_, _, off_stats, off_blocks) = *off.last().expect("a run");
    eprintln!(
        "value cache A/B over {ROUNDS} interleaved rounds ({}):
	on:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {} promotions, {} flushes, {on_blocks} blocks executed
	off: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {} promotions, {} flushes, {off_blocks} blocks executed
	delta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        on_stats.value_promotions,
        on_stats.value_flushes,
        off_stats.code_bytes,
        off_stats.value_promotions,
        off_stats.value_flushes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
    eprintln!(
        "fastest round: on {on_min:.3} ms, off {off_min:.3} ms ({:+.2}%)",
        (on_min - off_min) / off_min * 100.0
    );
}

/// Interleaved A/B of the direct-condition lowering, in one binary and one process.
///
/// The two configurations differ only in [`T1Config::direct_conditions`], so a change in
/// machine load affects both and the medians are the numbers to trust. The stats show what the
/// switch moved: a block that decides its terminating conditional branch from
/// `CpuState::nzcv` emits neither the entry restore nor the exit pack, and `code_bytes` is the
/// static half of the same effect.
///
/// Run with `cargo test -p rox-t1 --test coremark -- --ignored --nocapture`, optionally with
/// `ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100` for steady state.
#[test]
#[ignore]
fn bench_direct_conditions_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                direct_conditions: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, on_blocks) = *on.last().expect("a run");
    let (_, _, off_stats, off_blocks) = *off.last().expect("a run");
    eprintln!(
        "direct conditions A/B over {ROUNDS} interleaved rounds ({}):
	on:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {} direct entries, {} direct exits, {} packs, {} restores, {on_blocks} blocks
	off: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {} direct entries, {} direct exits, {} packs, {} restores, {off_blocks} blocks
	delta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        on_stats.direct_entries,
        on_stats.direct_conditions,
        on_stats.materialisations,
        on_stats.restores,
        off_stats.code_bytes,
        off_stats.direct_entries,
        off_stats.direct_conditions,
        off_stats.materialisations,
        off_stats.restores,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the flag-save coalescing, in one binary and one process.
#[test]
#[ignore]
fn bench_flag_save_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                coalesce_flag_saves: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|r| r.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|r| r.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "flag-save A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the `lahf`/`sahf` flag save, both with coalescing on.
#[test]
#[ignore]
fn bench_lahf_save_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                lahf_flag_saves: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|r| r.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|r| r.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "lahf save A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of caller-continuation flag liveness, in one binary and one process.
///
/// The two configurations differ only in [`T1Config::caller_flags`]. A `RET x30` is normally
/// an unknown exit, so a flag pass-through region ending in one makes its predecessor pack;
/// with the switch on, the pack is a conditional site that reads the caller-liveness byte and
/// is skipped when no compiled call site has a flag-reading continuation. The stats show the
/// packs that remain unconditional versus the conditional sites, and `caller_flags_bumps`
/// shows whether any call site actually turned the bit on (if it is zero, every site skipped).
///
/// Run with `cargo test -p rox-t1 --test coremark -- --ignored --nocapture`, optionally with
/// `ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100` for steady state.
#[test]
#[ignore]
fn bench_caller_flags_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(
            &guest,
            T1Config {
                caller_flags: true,
                ..T1Config::default()
            },
        ));
        off.push(timed_run(&guest, T1Config::default()));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let fastest = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        runs.iter().map(|run| run.0).fold(f64::INFINITY, f64::min)
    };
    let (on_min, off_min) = (fastest(&on), fastest(&off));
    let (_, _, on_stats, on_blocks) = *on.last().expect("a run");
    let (_, _, off_stats, off_blocks) = *off.last().expect("a run");
    eprintln!(
        "caller flags A/B over {ROUNDS} interleaved rounds ({}):
	on:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {} packs, {} conditional sites, {} bit bumps, {on_blocks} blocks
	off: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {} packs, {} conditional sites, {} bit bumps, {off_blocks} blocks
	delta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        on_stats.materialisations,
        on_stats.caller_flags_sites,
        on_stats.caller_flags_bumps,
        off_stats.code_bytes,
        off_stats.materialisations,
        off_stats.caller_flags_sites,
        off_stats.caller_flags_bumps,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
    eprintln!(
        "fastest round: on {on_min:.3} ms, off {off_min:.3} ms ({:+.2}%)",
        (on_min - off_min) / off_min * 100.0
    );
}

/// Interleaved A/B of the per-call-site liveness byte, in one binary and one process.
///
/// The two configurations differ only in [`T1Config::call_site_flags`], so a change in machine
/// load affects both and the medians are the numbers to trust. The stats show the trade: each
/// paired call site installs a byte (the live and dead counts say how many), each trusted
/// return skips its pack when the byte is zero (`materialisations` falls), and `ctx_gate_sites`
/// counts the exits that became conditional.
///
/// Run with `cargo test -p rox-t1 --test coremark -- --ignored --nocapture`, optionally with
/// `ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100` for steady state.
#[test]
#[ignore]
fn bench_call_site_flags_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(
            &guest,
            T1Config {
                call_site_flags: true,
                ..T1Config::default()
            },
        ));
        off.push(timed_run(&guest, T1Config::default()));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let fastest = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        runs.iter().map(|run| run.0).fold(f64::INFINITY, f64::min)
    };
    let (on_min, off_min) = (fastest(&on), fastest(&off));
    let (_, _, on_stats, on_blocks) = *on.last().expect("a run");
    let (_, _, off_stats, off_blocks) = *off.last().expect("a run");
    eprintln!(
        "call-site flags A/B over {ROUNDS} interleaved rounds ({}):
	on:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {} packs, {} gates, {}/{} live/dead sites, {on_blocks} blocks
	off: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {} packs, {} gates, {}/{} live/dead sites, {off_blocks} blocks
	delta: {:+.2}% wall, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        on_stats.materialisations,
        on_stats.ctx_gate_sites,
        on_stats.call_site_flags_live,
        on_stats.call_site_flags_dead,
        off_stats.code_bytes,
        off_stats.materialisations,
        off_stats.ctx_gate_sites,
        off_stats.call_site_flags_live,
        off_stats.call_site_flags_dead,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
    eprintln!(
        "fastest round: on {on_min:.3} ms, off {off_min:.3} ms ({:+.2}%)",
        (on_min - off_min) / off_min * 100.0
    );
}

/// Interleaved A/B of the cross-block flag-liveness memo, in one binary and one process.
///
/// Both configurations emit identical generated code; only the translation-time analysis
/// differs, so the wall delta is a translation-time delta at 20 iterations and dilutes with
/// guest iterations. The reported translate medians are the direct measurement.
#[test]
#[ignore]
fn bench_flag_liveness_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                cache_flag_liveness: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "flag-liveness memo A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the per-bit live-mask pack.
///
/// One binary, one switch: with `pack_masks` on an exit that only has to satisfy a `B.cond`
/// writes the bits that condition tests instead of all four, and a parked consumer carries the
/// partial tuple on without a pack of its own. The counters show how many packs actually shrank
/// (`partial_packs` and the `pack_masks` histogram), which is the expensive half of the change:
/// the rest of the work is analysis, reported by the translate medians.
#[test]
#[ignore]
fn bench_pack_masks_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                pack_masks: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "pack-mask A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {}/{} partial packs, masks {:?}\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {} packs\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        on_stats.partial_packs,
        on_stats.materialisations,
        on_stats.pack_masks,
        off_stats.code_bytes,
        off_stats.materialisations,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the pre-encoded full-mask home prologue and shared epilogue.
///
/// Generated code is byte-identical, so only translation time can move.
#[test]
#[ignore]
fn bench_precompute_homes_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                precompute_home_sequences: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").2.code_bytes,
        off.last().expect("a run").2.code_bytes,
        "the pre-encoded sequences must generate identical code"
    );
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    eprintln!(
        "precomputed home sequences A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% translate",
        guest.display(),
        on_stats.code_bytes,
        on_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
    );
}

/// Interleaved A/B of the out-of-line shared home sequences.
///
/// Generated code differs, so this is the gate for both size and speed. Run it with
/// ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100 (or 400) for steady state.
#[test]
#[ignore]
fn bench_shared_home_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for round in 0..ROUNDS {
        // Alternate which configuration runs first: a one-sided order biases the second run of
        // each pair with any frequency or thermal drift.
        let off_config = T1Config {
            shared_home_sequences: false,
            ..T1Config::default()
        };
        if round % 2 == 0 {
            on.push(timed_run(&guest, T1Config::default()));
            off.push(timed_run(&guest, off_config));
        } else {
            off.push(timed_run(&guest, off_config));
            on.push(timed_run(&guest, T1Config::default()));
        }
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "shared home sequences A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.1}% code",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the shared cold exit stubs.
///
/// Generated code differs, so this is the gate for both size and speed. Run it with
/// ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100 (or 400) for steady state.
#[test]
#[ignore]
fn bench_shared_exit_stubs_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for round in 0..ROUNDS {
        let off_config = T1Config {
            shared_exit_stubs: false,
            ..T1Config::default()
        };
        if round % 2 == 0 {
            on.push(timed_run(&guest, T1Config::default()));
            off.push(timed_run(&guest, off_config));
        } else {
            off.push(timed_run(&guest, off_config));
            on.push(timed_run(&guest, T1Config::default()));
        }
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "shared exit stubs A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes ({} exit, {} stub, {} indirect)\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes ({} exit, {} stub)\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.1}% code, {:+.1}% exit bytes",
        guest.display(),
        on_stats.code_bytes,
        on_stats.exit_bytes,
        on_stats.stub_bytes,
        on_stats
            .exit_bytes
            .saturating_sub(on_stats.flag_bytes + on_stats.stub_bytes + on_stats.align_bytes),
        off_stats.code_bytes,
        off_stats.exit_bytes,
        off_stats.stub_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
        (on_stats.exit_bytes as f64 - off_stats.exit_bytes as f64) / off_stats.exit_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of the per-PC cold-stub pool.
///
/// Both configurations execute the same guest and the same blocks; the pool only changes where
/// the cold half of a direct exit lives. The numbers to read are the translated bytes
/// (`code_bytes + pool_bytes`), the exit bytes, and the wall/translation medians.
#[test]
#[ignore]
fn bench_stub_pool_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for round in 0..ROUNDS {
        let on_config = T1Config {
            stub_pool: true,
            ..T1Config::default()
        };
        let off_config = T1Config::default();
        if round % 2 == 0 {
            on.push(timed_run(&guest, on_config));
            off.push(timed_run(&guest, off_config));
        } else {
            off.push(timed_run(&guest, off_config));
            on.push(timed_run(&guest, on_config));
        }
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    let on_total = on_stats.code_bytes + on_stats.pool_bytes;
    let off_total = off_stats.code_bytes + off_stats.pool_bytes;
    assert!(
        on_total < off_total,
        "the pool must shrink the translated bytes ({on_total} vs {off_total})"
    );
    assert!(
        on_stats.stub_bytes * 10 < off_stats.stub_bytes,
        "the pool must take almost all of the cold halves ({} vs {} bytes)",
        on_stats.stub_bytes,
        off_stats.stub_bytes
    );
    eprintln!(
        "cold-stub pool A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} blocks + {} pool = {} bytes ({} exit, {} stub, {} site)\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} blocks + {} pool = {} bytes ({} exit, {} stub)\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.1}% translated bytes, {:+.1}% exit bytes, {:+.1}% cache footprint",
        guest.display(),
        on_stats.code_bytes,
        on_stats.pool_bytes,
        on_total,
        on_stats.exit_bytes,
        on_stats.stub_bytes,
        on_stats.pool_sites,
        off_stats.code_bytes,
        off_stats.pool_bytes,
        off_total,
        off_stats.exit_bytes,
        off_stats.stub_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_total as f64 - off_total as f64) / off_total as f64 * 100.0,
        (on_stats.exit_bytes as f64 - off_stats.exit_bytes as f64) / off_stats.exit_bytes as f64
            * 100.0,
        (on_total as f64 - off_total as f64) / off_total as f64 * 100.0,
    );
}

/// Interleaved A/B of the compact cold exit sequence.
#[test]
#[ignore]
fn bench_compact_exits_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                compact_exits: false,
                ..T1Config::default()
            },
        ));
    }
    assert_eq!(
        on.last().expect("a run").3,
        off.last().expect("a run").3,
        "both configurations must execute the same number of blocks"
    );
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, _) = *on.last().expect("a run");
    let (_, _, off_stats, _) = *off.last().expect("a run");
    eprintln!(
        "compact exits A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// Interleaved A/B of splitting a block before an instruction T1 has no template for.
///
/// The on configuration compiles the prefix of `core_bench_state`'s entry block and takes one
/// T0 fallback step per unsupported vector instruction; the off configuration refuses every
/// block that contains one, so the dispatcher executes each prefix instruction under T0. The
/// measured T0 fallback counters in `profile_guest_run` are the direct evidence.
#[test]
#[ignore]
fn bench_split_unsupported_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    const ROUNDS: usize = 31;
    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..ROUNDS {
        on.push(timed_run(&guest, T1Config::default()));
        off.push(timed_run(
            &guest,
            T1Config {
                split_at_unsupported: false,
                ..T1Config::default()
            },
        ));
    }
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let (on_ms, on_compile) = median(&on);
    let (off_ms, off_compile) = median(&off);
    let (_, _, on_stats, on_blocks) = *on.last().expect("a run");
    let (_, _, off_stats, off_blocks) = *off.last().expect("a run");
    eprintln!(
        "split-at-unsupported A/B over {ROUNDS} interleaved rounds ({}):\n\ton:  {on_ms:.3} ms, {on_compile:.3} ms translate, {} bytes, {on_blocks} block calls\n\toff: {off_ms:.3} ms, {off_compile:.3} ms translate, {} bytes, {off_blocks} block calls\n\tdelta: {:+.2}% wall, {:+.2}% translate, {:+.2}% code size",
        guest.display(),
        on_stats.code_bytes,
        off_stats.code_bytes,
        (on_ms - off_ms) / off_ms * 100.0,
        (on_compile - off_compile) / off_compile * 100.0,
        (on_stats.code_bytes as f64 - off_stats.code_bytes as f64) / off_stats.code_bytes as f64
            * 100.0,
    );
}

/// One translation-only measurement: compile the whole guest once with the profiler off.
///
/// Intended for a callgrind run that toggles collection only inside T1::compile, so the
/// translation path is profiled without the guest execution or the test harness:
///
///     cargo test -p rox-t1 --test coremark --no-run
///     valgrind --tool=callgrind --callgrind-out-file=cg.out \
///       --toggle-collect='*T1::compile*' target/debug/deps/coremark-* \
///       --ignored --nocapture bench_translate_once
#[test]
#[ignore]
fn bench_translate_once() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    let (wall, translate, stats, blocks) = timed_run(&guest, T1Config::default());
    eprintln!(
        "one run of {}: {wall:.3} ms, {translate:.3} ms translate, {} bytes, {blocks} block calls, {stats:?}",
        guest.display(),
        stats.code_bytes
    );
}

/// A/B the decoded-block cache on the real CoreMark block corpus, without executing the guest.
///
/// Run with `cargo test -p rox-t1 --test coremark -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_decode_cache_translation() {
    let (_, jit, _) = run(true, true, false);
    let pcs: Vec<u64> = jit
        .expect("profiled run returns the JIT")
        .profile()
        .iter()
        .map(|block| block.guest_pc)
        .collect();
    // The guest memory is identity-mapped in this process, so it can only exist once at a
    // time: load it after the profiled run has dropped its own mapping.
    let (mem, state) = load_image();
    assert!(pcs.len() > 400, "unexpected corpus size {}", pcs.len());

    let compile_corpus = |decode_cache: bool| -> f64 {
        let mut cache = rox_cache::Cache::new(4 << 20).expect("code cache");
        let config = T1Config {
            chain: true,
            decode_cache,
            ..T1Config::default()
        };
        let mut jit = T1::new(config);
        let start = std::time::Instant::now();
        for &pc in &pcs {
            jit.compile(&mut cache, &state, &mem, pc, Persona::baseline())
                .expect("corpus block compiles");
        }
        start.elapsed().as_nanos() as f64 / 1e6
    };

    let mut on = Vec::new();
    let mut off = Vec::new();
    for _ in 0..12 {
        on.push(compile_corpus(true));
        off.push(compile_corpus(false));
    }
    on.sort_by(f64::total_cmp);
    off.sort_by(f64::total_cmp);
    eprintln!(
        "corpus {} blocks: on {:.3} ms, off {:.3} ms (medians), saved {:.1}%",
        pcs.len(),
        on[on.len() / 2],
        off[off.len() / 2],
        (off[off.len() / 2] - on[on.len() / 2]) / off[off.len() / 2] * 100.0
    );
}

/// Dynamic guest-register pressure over the translated CoreMark blocks.
///
/// Runs the guest in count mode (one dispatcher call per block) with the profiler on, then
/// joins each block's execution count with the per-instruction register masks
/// (rox_t1::InstSpan::reads / rox_t1::InstSpan::writes). The result is the number of executed
/// guest instructions that read or write each register: the histogram the home-set work has to
/// choose from. An operation the effect helper does not classify is skipped rather than counted
/// against every register.
///
/// Run it with ROX_T1_GUEST=$PWD/target/guests/coremark100 (or 400) for steady state:
///
///     cargo test -p rox-t1 --test coremark -- --ignored --nocapture profile_register_pressure
#[test]
#[ignore]
fn profile_register_pressure() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let (snap, jit, execs) = run(true, true, true);
    assert!(
        String::from_utf8_lossy(&snap.output).contains("crcfinal"),
        "the profile run must print its CRC line"
    );
    let jit = jit.expect("a T1 run returns the JIT");
    let mut reads = [0u64; 32];
    let mut writes = [0u64; 32];
    let mut static_reads = [0u64; 32];
    let mut static_writes = [0u64; 32];
    let mut executed = 0u64;
    let mut unknown = 0u64;
    for block in jit.profile() {
        let count = execs.get(&block.guest_pc).copied().unwrap_or(0);
        if count == 0 {
            continue;
        }
        executed += count;
        for span in &block.insts {
            if span.reads == u32::MAX || span.writes == u32::MAX {
                unknown += count;
                continue;
            }
            for reg in 0..32 {
                let bit = 1u32 << reg;
                if span.reads & bit != 0 {
                    reads[reg] += count;
                    static_reads[reg] += 1;
                }
                if span.writes & bit != 0 {
                    writes[reg] += count;
                    static_writes[reg] += 1;
                }
            }
        }
    }
    let name = |reg: usize| -> String {
        if reg == 31 {
            "sp".to_string()
        } else {
            format!("x{reg}")
        }
    };
    let mut rows: Vec<(usize, u64)> = (0..31)
        .filter(|reg| reads[*reg] + writes[*reg] > 0)
        .map(|reg| (reg, reads[reg] + writes[reg]))
        .collect();
    rows.sort_by_key(|&(_, total)| std::cmp::Reverse(total));
    eprintln!(
        "register pressure: {executed} block executions, {unknown} unclassified instruction executions"
    );
    eprintln!(
        "{:<4} {:>12} {:>12} {:>12} {:>10} {:>10}",
        "reg", "reads", "writes", "total", "sites-r", "sites-w"
    );
    for (reg, total) in rows {
        eprintln!(
            "{:<4} {:>12} {:>12} {:>12} {:>10} {:>10}",
            name(reg),
            reads[reg],
            writes[reg],
            total,
            static_reads[reg],
            static_writes[reg]
        );
    }
    // The historical hottest unmapped register must be in the profile.
    assert!(
        (0..31).any(|reg| reg == 19 && reads[reg] + writes[reg] > 0),
        "the profile must include x19"
    );
}

/// Build the x0..x4 + SP map with extra guest homes, for the register-map A/B.
fn map_with(extra: &[(u8, HostReg)]) -> RegisterMap {
    let mut homes: Vec<(u8, HostReg)> = vec![
        (0, HostReg::RBX),
        (1, HostReg::R12),
        (2, HostReg::R13),
        (3, HostReg::R14),
        (4, HostReg::R15),
    ];
    homes.extend_from_slice(extra);
    RegisterMap::from_homes(&homes, Some(HostReg::RBP)).expect("the extra homes are supported")
}

/// Interleaved A/B of candidate home sets on real CoreMark code.
///
/// Every configuration runs in the same binary and the same process, one after another in each
/// round, so host noise affects all of them. The default (x0..x4 + SP) is the baseline; each
/// candidate adds static homes in the free caller-saved host registers. A candidate that does
/// not beat the baseline on the medians is not a win.
///
/// Run with:
///
///     cargo test -p rox-t1 --test coremark -- --ignored --nocapture bench_register_map_ab
///
/// Add ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100 (or 400) for steady state and
/// ROX_T1_BENCH_ROUNDS=n to change the round count.
#[test]
#[ignore]
fn bench_register_map_ab() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    let rounds: usize = std::env::var("ROX_T1_BENCH_ROUNDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(21);
    // (label, extra homes). R10 is the lahf save register, so a map that takes it also
    // disables the lahf form; that is part of the candidate's measured cost.
    let candidates: &[(&str, &[(u8, HostReg)])] = &[
        ("x0-x4", &[]),
        ("x19", &[(19, HostReg::R8)]),
        ("x19+x5", &[(19, HostReg::R8), (5, HostReg::R9)]),
        ("x19+x20", &[(19, HostReg::R8), (20, HostReg::R9)]),
        ("x19+x23", &[(19, HostReg::R8), (23, HostReg::R9)]),
        (
            "x19+x20+x5",
            &[(19, HostReg::R8), (20, HostReg::R9), (5, HostReg::R10)],
        ),
    ];
    let configs: Vec<(&str, T1Config)> = candidates
        .iter()
        .map(|&(label, extra)| {
            (
                label,
                T1Config {
                    register_map: map_with(extra),
                    ..T1Config::default()
                },
            )
        })
        .collect();
    // The winning candidate must be the shipped default.
    assert_eq!(
        configs
            .iter()
            .find(|(label, _)| *label == "x19+x20")
            .expect("the winner is in the table")
            .1
            .register_map,
        RegisterMap::t1_default(),
        "the measured winner must be the default map"
    );
    let mut runs: Vec<Vec<(f64, f64, rox_t1::T1Stats, u64)>> =
        (0..configs.len()).map(|_| Vec::new()).collect();
    for round in 0..rounds {
        // Rotate the order so the fixed candidate list cannot bias one configuration by always
        // running it after (or before) the same neighbour.
        for offset in 0..configs.len() {
            let index = (round + offset) % configs.len();
            runs[index].push(timed_run(&guest, configs[index].1));
        }
    }
    let median = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        let mut times: Vec<f64> = runs.iter().map(|run| run.0).collect();
        times.sort_by(f64::total_cmp);
        let mut compiles: Vec<f64> = runs.iter().map(|run| run.1).collect();
        compiles.sort_by(f64::total_cmp);
        (times[times.len() / 2], compiles[compiles.len() / 2])
    };
    let fastest = |runs: &[(f64, f64, rox_t1::T1Stats, u64)]| {
        runs.iter().map(|run| run.0).fold(f64::INFINITY, f64::min)
    };
    let (base_ms, _) = median(&runs[0]);
    eprintln!(
        "register-map A/B on {} ({} rounds): baseline {base_ms:.3} ms",
        guest.display(),
        rounds
    );
    eprintln!(
        "{:<14} {:>10} {:>10} {:>10} {:>10} {:>10} {:>8}",
        "map", "median ms", "fastest", "delta", "translate", "code", "blocks"
    );
    for (index, (label, config)) in configs.iter().enumerate() {
        let (ms, compile) = median(&runs[index]);
        let stats = runs[index].last().expect("a run").2;
        let blocks = runs[index].last().expect("a run").3;
        eprintln!(
            "{:<14} {:>10.3} {:>10.3} {:>9.2}% {:>10.3} {:>10} {:>8}",
            label,
            ms,
            fastest(&runs[index]),
            (ms - base_ms) / base_ms * 100.0,
            compile,
            stats.code_bytes,
            blocks
        );
        assert!(
            config.register_map.is_supported(),
            "{label}: map must be supported"
        );
    }
}

/// One timed run with a map selected by ROX_T1_MAP, for an external instruction-count A/B.
///
/// ROX_T1_MAP=base selects x0..x4 + SP; anything else selects the shipped default. Run the
/// test binary under callgrind (or any instruction counter) once per value and compare the
/// totals; the in-process benchmark interleaves the same two configurations but wall time also
/// sees code placement, so this is the instruction-count cross-check.
#[test]
#[ignore]
fn bench_register_map_single() {
    if !fixture_path().exists() {
        eprintln!(
            "skipping: {} is missing; run cargo xtask coremark",
            fixture_path().display()
        );
        return;
    }
    let guest = std::env::var_os("ROX_T1_BENCH_GUEST")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(fixture_path);
    let label = std::env::var("ROX_T1_MAP").unwrap_or_else(|_| "default".to_string());
    let map = match label.as_str() {
        "base" => map_with(&[]),
        "x5" => map_with(&[(5, HostReg::R8)]),
        "x8" => map_with(&[(8, HostReg::R8)]),
        "x19" => map_with(&[(19, HostReg::R8)]),
        "x20" => map_with(&[(20, HostReg::R8)]),
        "x21" => map_with(&[(21, HostReg::R8)]),
        "x23" => map_with(&[(23, HostReg::R8)]),
        "x19+x5" => map_with(&[(19, HostReg::R8), (5, HostReg::R9)]),
        "x19+x20" => map_with(&[(19, HostReg::R8), (20, HostReg::R9)]),
        "x19+x23" => map_with(&[(19, HostReg::R8), (23, HostReg::R9)]),
        "default" => RegisterMap::t1_default(),
        other => panic!("unknown ROX_T1_MAP={other}"),
    };
    let (ms, compile, stats, blocks) = timed_run(
        &guest,
        T1Config {
            register_map: map,
            ..T1Config::default()
        },
    );
    eprintln!(
        "single {label}: {ms:.3} ms, {compile:.3} ms translate, {} bytes, {blocks} block calls, {stats:?}",
        stats.code_bytes
    );
}
