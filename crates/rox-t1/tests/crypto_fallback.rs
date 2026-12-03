//! Crypto-fallback regression tests: guest flags must survive an unsupported instruction and
//! the flag-clobbering host sequence a bitfield template emits.
//!
//! # The bug these pin
//!
//! T1 used to refuse AES/SHA/PMULL blocks and execute one T0 instruction instead, which is
//! correct. (They now stay in the JIT: AES on AES-NI templates, the rest through the
//! single-instruction helper call; the guests below still pin the flag bookkeeping around them.)
//! What was *not* correct, in an earlier revision of the bitfield templates added for template
//! shapes, was their flag bookkeeping: `clobbers_flags` classified every minimal bitfield shape
//! as flag-clean, including the generic shift/mask chain, which emits an x86 `shr`/`sar`/`shl`.
//! A guest block that
//! re-tests flags produced before such a bitfield (a compiler emits exactly that for
//! `if (out_len < 4095) ...` followed by another branch on the same compare) then branched on
//! the shift's flags instead of the guest's. The crypto fixture's hex emitter does this while
//! emitting newlines, so `ROX_JIT=1` truncated and garbled its output even though T0 (and T2,
//! which has no such template) were byte-exact.
//!
//! The first test is a hand-written guest: an AES instruction (forced T0 fallback) followed by
//! a compare, a bitfield and two conditional branches, a write(1, ...) and exit(0). It fails if
//! the shift clobbers the compare flags. The second test runs the real crypto fixture in
//! lockstep against T0 and compares every block boundary, when the fixture has been built.
//!
//! Both tests run T1 with chaining, call pairing and indirect dispatch **off** so one
//! `run_block` executes exactly one guest block and a per-block instruction counter lines up
//! with a T0 single-step trace.

mod common;

use common::{CODE_OFF, GuestMem};
use rox_a64::Persona;
use rox_interp::{Trap, step_with};
use rox_mem::{AddressSpace, HostSpace, Memory, Perms, VmaKind};
use rox_state::CpuState;
use rox_t1::{BlockExit, T1, T1Config, TranslatedBlock};
use std::collections::HashMap;

/// Guest stack pointer for the hand-written guest: inside `common::GuestMem`.
const STACK: usize = 0x1_0000;

/// One translated configuration: one block per `run_block` call.
fn one_block_config() -> T1Config {
    T1Config {
        chain: false,
        call_pairing: false,
        indirect_dispatch: false,
        // The lockstep comparison assumes a call retires the whole block; a superblock side
        // exit can leave early, so compare plain basic blocks.
        superblocks: false,
        ..T1Config::default()
    }
}

/// A write/exit syscall handler with captured output, shared by both tests.
#[derive(Default)]
struct Syscalls {
    output: Vec<u8>,
    exit: Option<i64>,
}

impl Syscalls {
    /// Emulate the syscall whose number is in `x8`. Returns true when the guest exited.
    fn dispatch(&mut self, state: &mut CpuState, mem: &mut impl Memory) -> bool {
        let result: i64 = match state.x[8] {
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
            93 | 94 => {
                self.exit = Some(state.x[0] as i64);
                return true;
            }
            _ => -38,
        };
        state.x[0] = result as u64;
        false
    }
}

/// Run one T0 instruction, dispatching its syscall and advancing past the SVC.
fn t0_step(state: &mut CpuState, mem: &mut GuestMem, sys: &mut Syscalls, persona: Persona) {
    match step_with(state, mem, &persona) {
        Ok(()) => {}
        Err(Trap::Syscall { .. }) => {
            if !sys.dispatch(state, mem) {
                state.pc = state.pc.wrapping_add(4);
            }
        }
        Err(trap) => panic!("T0 trap at {:#x}: {trap:?}", state.pc),
    }
}

/// The architectural state a lockstep boundary compares.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Snap {
    x: [u64; 31],
    sp: u64,
    pc: u64,
    v: [u128; 32],
    fpcr: u32,
    fpsr: u32,
}

impl Snap {
    fn of(state: &CpuState) -> Snap {
        Snap {
            x: state.x,
            sp: state.sp,
            pc: state.pc,
            v: state.v,
            fpcr: state.fpcr,
            fpsr: state.fpsr,
        }
    }
}

/// Run a hand-written program on T0 and T1 (with per-instruction T0 fallback) and compare the
/// complete architectural state, the guest memory image and the captured output.
fn run_hand_written(label: &str, words: &[u32]) -> (CpuState, Vec<u8>, u64) {
    let persona = Persona::baseline();
    let setup = |base: u64| {
        let mut state = CpuState::new();
        state.sp = base + STACK as u64;
        state
    };

    // One buffer for both runs, restored in between: guest pointers (SP, and every register
    // derived from it) are host addresses, so both tiers must see the same base. Two separate
    // buffers only agreed when the allocator happened to hand the second one the first one's
    // freed memory, which a parallel test thread can take first.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let initial = mem.snapshot();

    // T0 reference.
    let (t0, t0_mem, t0_out, _) = {
        let mut state = setup(mem.base());
        state.pc = mem.addr(CODE_OFF);
        let mut sys = Syscalls::default();
        let mut steps = 0u64;
        while sys.exit.is_none() {
            t0_step(&mut state, &mut mem, &mut sys, persona);
            steps += 1;
            assert!(steps < 10_000, "{label}: T0 did not exit");
        }
        (state, mem.snapshot(), sys.output, steps)
    };

    // T1 with one T0 instruction per refused block.
    mem.restore(&initial);
    let mut state = setup(mem.base());
    state.pc = mem.addr(CODE_OFF);
    let mut sys = Syscalls::default();
    let mut cache = common::new_cache();
    let mut jit = T1::new(one_block_config());
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut fallbacks = 0u64;
    let mut steps = 0u64;
    while sys.exit.is_none() {
        steps += 1;
        assert!(steps < 10_000, "{label}: T1 did not exit");
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => match jit.compile(&mut cache, &state, &mem, pc, persona) {
                Ok(block) => {
                    blocks.insert(pc, block);
                    block
                }
                Err(rox_t1::T1Error::Unsupported { .. }) => {
                    fallbacks += 1;
                    t0_step(&mut state, &mut mem, &mut sys, persona);
                    continue;
                }
                Err(error) => panic!("{label}: T1 compile at {pc:#x}: {error}"),
            },
        };
        // With a memory object, so an instruction lifted through the helper call has a context.
        match jit
            .run_block_with_mem(&block, &mut state, &mut mem)
            .expect("block runs")
        {
            BlockExit::NextPc(_) => {}
            BlockExit::Syscall { .. } => {
                if !sys.dispatch(&mut state, &mut mem) {
                    state.pc = state.pc.wrapping_add(4);
                }
            }
            BlockExit::Stop { .. } => break,
        }
    }

    assert_eq!(
        sys.output, t0_out,
        "{label}: captured write() differs from T0"
    );
    assert_eq!(state.x, t0.x, "{label}: x0..x30 differ from T0");
    assert_eq!(state.sp, t0.sp, "{label}: SP differs from T0");
    assert_eq!(state.pc, t0.pc, "{label}: PC differs from T0");
    assert_eq!(state.v, t0.v, "{label}: v0..v31 differ from T0");
    assert_eq!(
        mem.snapshot(),
        t0_mem,
        "{label}: guest memory differs from T0"
    );
    (state, sys.output, fallbacks)
}

/// Flags produced before a bitfield must survive the bitfield's x86 shift, including when the
/// instruction immediately before the bitfield is an unsupported crypto instruction.
///
/// The guest writes 'A' when the compare's Z flag survives the `ubfm` and 'B' when the shift
/// clobbers it. Both branches are taken via the same flags, as a compiler emits for
/// `if (out_len < 4095) { ...; if (something) ... }`.
#[test]
fn bitfield_flags_survive_aes_fallback_before_write() {
    const AESE_V0_V1: u32 = 0x4e28_4820;
    // movz w0, #2; cmp w0, #2; lsr w2, w0, #1 (= ubfm w2, w0, #1, #31)
    const MOVZ_W0_2: u32 = 0x5280_0040;
    const CMP_W0_2: u32 = 0x7100_081f;
    const LSR_W2_W0_1: u32 = 0x5301_7c02;
    // b.eq +12 (skip the 'B' arm and its b +8); movz w3, #0x42; b +8; movz w3, #0x41
    const B_EQ_EQ: u32 = 0x5400_0060;
    const MOVZ_W3_B: u32 = 0x5280_0843;
    const B_DONE: u32 = 0x1400_0002;
    const MOVZ_W3_A: u32 = 0x5280_0823;
    // done: sub sp, sp, #16; strb w3, [sp]; mov x1, sp
    const SUB_SP_16: u32 = 0xd100_43ff;
    const STRB_W3_SP: u32 = 0x3900_03e3;
    const ADD_X1_SP_0: u32 = 0x9100_03e1;
    // write(1, sp, 1); exit(0)
    const MOVZ_W0_1: u32 = 0x5280_0020;
    const MOVZ_W2_1: u32 = 0x5280_0022;
    const MOVZ_W8_WRITE: u32 = 0x5280_0808;
    const SVC: u32 = 0xd400_0001;
    const MOVZ_W0_0: u32 = 0x5280_0000;
    const MOVZ_W8_EXIT: u32 = 0x5280_0ba8;

    let words = [
        AESE_V0_V1,
        MOVZ_W0_2,
        CMP_W0_2,
        LSR_W2_W0_1,
        B_EQ_EQ,
        MOVZ_W3_B,
        B_DONE,
        MOVZ_W3_A,
        SUB_SP_16,
        STRB_W3_SP,
        ADD_X1_SP_0,
        MOVZ_W0_1,
        MOVZ_W2_1,
        MOVZ_W8_WRITE,
        SVC,
        MOVZ_W0_0,
        MOVZ_W8_EXIT,
        SVC,
    ];
    let (state, output, fallbacks) = run_hand_written("aes/bitfield/flags", &words);
    assert_eq!(fallbacks, 0, "the AESE must stay in the JIT");
    assert_eq!(
        output, b"A",
        "the compare's Z flag must survive the bitfield"
    );
    assert_eq!(
        state.x[3], 0x41,
        "the taken branch must be the cmp-equal one"
    );
}

#[test]
fn carry_chain_flags_survive_an_adc_fallback() {
    // The carry chain below is split by a branch, so ADDS and ADC are different blocks. T1 has
    // no ADC/SBC template: the consumer block is refused and the dispatcher runs that one
    // instruction in T0. The producer block must therefore pack the carry for the fallback.
    // The flags summary used to classify ADC/SBC as pure flag writers (they read C and write
    // NZCV), so the producer was told NEVER and skipped the pack; the fallback then read stale
    // host flags. OpenSSL's SHA-256 length accumulation is the same `adds w3,w3,w4` /
    // `adc w4,w5,w6` shape, which made EVP_Digest("abc", SHA-256) return a wrong digest under
    // T1 while T0/T2 were correct.
    //
    // The `cmp w0,w0` after the carry consumer is needed: it makes the consumer block a flag
    // *writer* as far as the summary can see, which is the shape that let a pre-fix analysis
    // answer NEVER for the producer's exit. Without it the trailing SVC would answer the
    // conservative ALL and hide the read.
    //
    // movn w3,#0 ; movz w4,#1 ; adds w3,w3,w4 ; b +8 ; nop ; adc w4,w5,w6 ; cmp w0,w0 ; exit(0)
    const ADC_W: &[u32] = &[
        0x1280_0003,
        0x5280_0024,
        0x2b04_0063,
        0x1400_0002,
        0xd503_201f,
        0x1a06_00a4,
        0x6b00_001f,
        0x5280_0000,
        0x5280_0ba8,
        0xd400_0001,
    ];
    // movn x3,#0 ; movz x4,#1 ; adds x3,x3,x4 ; b +8 ; nop ; adc x4,x5,x6 ; cmp x0,x0 ; exit(0)
    const ADC_X: &[u32] = &[
        0x9280_0003,
        0xd280_0024,
        0xab04_0063,
        0x1400_0002,
        0xd503_201f,
        0x9a06_00a4,
        0xeb00_001f,
        0x5280_0000,
        0x5280_0ba8,
        0xd400_0001,
    ];
    // movz w3,#9 ; movz w4,#4 ; subs w3,w3,w4 ; b +8 ; nop ; sbc w4,w5,w6 ; cmp w0,w0 ; exit(0)
    const SBC_W: &[u32] = &[
        0x5280_0123,
        0x5280_0084,
        0x6b04_0063,
        0x1400_0002,
        0xd503_201f,
        0x5a06_00a4,
        0x6b00_001f,
        0x5280_0000,
        0x5280_0ba8,
        0xd400_0001,
    ];
    // movz x3,#9 ; movz x4,#4 ; subs x3,x3,x4 ; b +8 ; nop ; sbc x4,x5,x6 ; cmp x0,x0 ; exit(0)
    const SBC_X: &[u32] = &[
        0xd280_0123,
        0xd280_0084,
        0xeb04_0063,
        0x1400_0002,
        0xd503_201f,
        0xda06_00a4,
        0xeb00_001f,
        0x5280_0000,
        0x5280_0ba8,
        0xd400_0001,
    ];
    for &(name, words, expected) in &[
        ("adc/w", ADC_W, 1u64),
        ("adc/x", ADC_X, 1u64),
        ("sbc/w", SBC_W, 0u64),
        ("sbc/x", SBC_X, 0u64),
    ] {
        // ADC/SBC are native T1 templates now (they used to take the T0 fallback); the carry
        // the producer block left must still reach them across the block boundary.
        let (state, _output, _fallbacks) = run_hand_written(name, words);
        assert_eq!(
            state.x[4], expected,
            "{name}: the carry from the producer block must reach the ADC/SBC"
        );
    }
}

// ---------------------------------------------------------------- crypto fixture lockstep

/// Guest load base of the crypto fixture (its first PT_LOAD p_vaddr).
const LOAD_BASE: u64 = 0x40_0000;
/// Top of the synthetic guest stack for the fixture.
const STACK_TOP: u64 = 0x7fff_0000_0000;
/// Size of the synthetic guest stack.
const STACK_SIZE: u64 = 0x1_0000;
/// Guest instructions the fixture may execute before the test declares it hung.
const FIXTURE_BUDGET: u64 = 200_000;

/// Minimal ELF64 PT_LOAD view: entry and (vaddr, bytes, memsz) segments.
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
            if u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) != 1 {
                continue;
            }
            let offset = u64::from_le_bytes(bytes[at + 8..at + 16].try_into().unwrap()) as usize;
            let vaddr = u64::from_le_bytes(bytes[at + 16..at + 24].try_into().unwrap());
            let filesz = u64::from_le_bytes(bytes[at + 32..at + 40].try_into().unwrap()) as usize;
            let memsz = u64::from_le_bytes(bytes[at + 40..at + 48].try_into().unwrap());
            let data = if filesz == 0 {
                Vec::new()
            } else {
                bytes[offset..offset + filesz].to_vec()
            };
            segments.push((vaddr, data, memsz));
        }
        Elf { entry, segments }
    }
}

/// Map the fixture and its stack into a fresh identity-mapped guest space.
fn load_fixture(path: &std::path::Path) -> (HostSpace, CpuState) {
    let bytes = std::fs::read(path).expect("read the crypto fixture");
    let elf = Elf::parse(&bytes);
    let mut mem = HostSpace::with_regions(&[
        (LOAD_BASE, LOAD_BASE + 0x4_0000),
        (STACK_TOP - STACK_SIZE, STACK_TOP),
    ]);
    for (vaddr, data, memsz) in &elf.segments {
        let start = vaddr & !0xfff;
        let end = (vaddr + memsz + 0xfff) & !0xfff;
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
    state.sp = STACK_TOP - 0x100;
    mem.write(state.sp, &0u64.to_le_bytes())
        .expect("initial stack");
    (mem, state)
}

/// FNV-1a over a byte slice.
fn fnv(bytes: &[u8], seed: u64) -> u64 {
    let mut value = seed;
    for &byte in bytes {
        value ^= u64::from(byte);
        value = value.wrapping_mul(0x100_0000_01b3);
    }
    value
}

/// Hash every mapped page of the guest space.
fn memory_hash(mem: &HostSpace) -> u64 {
    let mut value = 0xcbf2_9ce4_8422_2325u64;
    for vma in mem.vmas() {
        let mut at = vma.start;
        while at < vma.end {
            let mut page = [0u8; 4096];
            if mem.read(at, &mut page).is_ok() {
                value = fnv(&page, value);
            }
            at += 4096;
        }
    }
    value
}

/// Run the crypto fixture on T0, one instruction at a time, returning a per-instruction state
/// trace, the captured output and the final memory hash.
fn run_fixture_t0(path: &std::path::Path, persona: Persona) -> (Vec<Snap>, Vec<u8>, u64, u64) {
    let (mut mem, mut state) = load_fixture(path);
    let mut sys = Syscalls::default();
    let mut trace = Vec::new();
    let mut steps = 0u64;
    while sys.exit.is_none() {
        steps += 1;
        assert!(steps < FIXTURE_BUDGET, "crypto fixture hung on T0");
        match step_with(&mut state, &mut mem, &persona) {
            Ok(()) => {}
            Err(Trap::Syscall { .. }) => {
                trace.push(Snap::of(&state));
                if !sys.dispatch(&mut state, &mut mem) {
                    state.pc = state.pc.wrapping_add(4);
                }
                continue;
            }
            Err(trap) => panic!("T0 trap at {:#x}: {trap:?}", state.pc),
        }
        trace.push(Snap::of(&state));
    }
    (trace, sys.output, steps, memory_hash(&mem))
}

/// Run the crypto fixture on T1 with a per-instruction T0 fallback, checking every block
/// boundary against the T0 trace.
fn run_fixture_t1(path: &std::path::Path, persona: Persona, trace: &[Snap]) -> (Vec<u8>, u64, u64) {
    let (mut mem, mut state) = load_fixture(path);
    let mut sys = Syscalls::default();
    let mut cache = rox_cache::Cache::new(4 << 20).expect("code cache");
    let mut jit = T1::new(one_block_config());
    let mut blocks: HashMap<u64, TranslatedBlock> = HashMap::new();
    let mut insns = 0usize;
    let mut fallbacks = 0u64;
    while sys.exit.is_none() {
        let pc = state.pc;
        let block = match blocks.get(&pc) {
            Some(block) => *block,
            None => match jit.compile(&mut cache, &state, &mem, pc, persona) {
                Ok(block) => {
                    blocks.insert(pc, block);
                    block
                }
                Err(rox_t1::T1Error::Unsupported { .. }) => {
                    fallbacks += 1;
                    insns += 1;
                    match step_with(&mut state, &mut mem, &persona) {
                        Ok(()) => {}
                        Err(Trap::Syscall { .. }) => {
                            if let Some(expected) = trace.get(insns - 1) {
                                assert_eq!(
                                    Snap::of(&state),
                                    *expected,
                                    "fallback at {pc:#x} (instruction {insns}) diverged from T0"
                                );
                            }
                            if !sys.dispatch(&mut state, &mut mem) {
                                state.pc = state.pc.wrapping_add(4);
                            }
                        }
                        Err(trap) => panic!("T1 fallback trap at {pc:#x}: {trap:?}"),
                    }
                    continue;
                }
                Err(error) => panic!("T1 compile at {pc:#x}: {error}"),
            },
        };
        let count = block.guest_insns() as usize;
        let exit = jit.run_block(&block, &mut state).expect("block runs");
        insns += count;
        assert!(insns <= trace.len(), "T1 executed past the T0 trace");
        assert_eq!(
            Snap::of(&state),
            trace[insns - 1],
            "block {pc:#x} (kind {:?}, {} instructions, total {insns}) diverged from T0",
            block.kind,
            count
        );
        match exit {
            BlockExit::NextPc(_) => {}
            BlockExit::Syscall { .. } => {
                if !sys.dispatch(&mut state, &mut mem) {
                    state.pc = state.pc.wrapping_add(4);
                }
            }
            BlockExit::Stop { .. } => break,
        }
    }
    assert_eq!(
        insns,
        trace.len(),
        "T1 and T0 executed different instruction counts"
    );
    (sys.output, fallbacks, memory_hash(&mem))
}

/// The real crypto fixture must match T0 byte for byte and block for block under T1.
#[test]
fn crypto_fixture_matches_t0_under_t1_fallback() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/crypto-fixture/crypto_ops");
    if !path.exists() {
        eprintln!(
            "skipping: {} is missing; build it with the crypto differential test",
            path.display()
        );
        return;
    }
    let persona = Persona::baseline();
    let (trace, t0_output, t0_steps, t0_memory) = run_fixture_t0(&path, persona);
    if let Ok(expected) = std::fs::read(path.with_extension("stdout")) {
        assert_eq!(
            t0_output, expected,
            "T0 output differs from the qemu reference"
        );
    }
    // The T0 reference must be the known-good qemu output, not merely self-consistent.
    let text = String::from_utf8_lossy(&t0_output);
    assert!(
        text.contains("aes128_ct 69c4e0d86a7b0430d8cdb78070b4c55a"),
        "unexpected T0 fixture output:\n{text}"
    );
    let (t1_output, fallbacks, t1_memory) = run_fixture_t1(&path, persona, &trace);
    // Register-only SIMD/crypto now runs through the single-instruction helper instead of
    // refusing the whole block, so far fewer instructions fall back; the lockstep check only
    // needs the T0 fallback path to be exercised.
    assert!(
        fallbacks >= 100,
        "expected the crypto fixture to exercise T0 fallback, got {fallbacks}"
    );
    assert_eq!(t1_output, t0_output, "T1 and T0 fixture output differ");
    assert_eq!(t1_memory, t0_memory, "T1 and T0 fixture memory differ");
    assert_eq!(t0_steps, trace.len() as u64);
}
