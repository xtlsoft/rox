//! Shared differential harness: identity-mapped guest memory plus a T0/T1 runner pair.
//!
//! Every test builds a tiny guest program as raw instruction words, runs it on T0 (the
//! reference interpreter) and on T1 (the template JIT) from identical state, and compares the
//! complete architectural state and the guest memory image.

#![allow(dead_code)]

use core::sync::atomic::{AtomicU64, Ordering};

use rox_a64::Persona;
use rox_cache::Cache;
use rox_interp::{Trap, step};
use rox_mem::{GuestAddr, MemError, MemErrorKind, Memory};
use rox_state::CpuState;
use rox_t1::{BlockExit, FlagsPolicy, T1, T1Config};

/// Offset of the guest program inside the test memory.
pub const CODE_OFF: usize = 0x1000;
/// Offset of the guest data area inside the test memory.
pub const DATA_OFF: usize = 0x8000;
/// Size of the identity-mapped test memory.
pub const MEM_SIZE: usize = 0x2_0000;

/// Instructions T0 may execute before the test is declared hung.
const T0_LIMIT: usize = 100_000;
/// Blocks T1 may execute before the test is declared hung.
const T1_LIMIT: usize = 20_000;

/// Code-cache bases handed out to tests, so parallel tests in one process never collide.
static NEXT_CACHE_BASE: AtomicU64 = AtomicU64::new(0x4000_0000);

/// A fresh 64 KiB code cache at a base no other test in this process is using.
pub fn new_cache() -> Cache {
    // 128 KiB is exactly the two-view reservation of a 64 KiB cache, so the bases stay
    // unique (NOREPLACE) while a large differential sweep does not run the counter past the
    // u32 code-address limit.
    //
    // A sweep with more cases than the 3 GiB window has slots wraps around and reuses the
    // bases of caches that were dropped since; a base that is still mapped fails NOREPLACE
    // and the next one is tried.
    const FIRST: u64 = 0x4000_0000;
    const SPAN: u64 = 0xC000_0000 - (1 << 17);
    let mut last = None;
    for _ in 0..4096 {
        let next = NEXT_CACHE_BASE.fetch_add(1 << 17, Ordering::Relaxed);
        let base = FIRST + (next - FIRST) % SPAN;
        match Cache::new_at(base, 1 << 16) {
            Ok(cache) => return cache,
            Err(error) => last = Some(error),
        }
    }
    panic!("64 KiB code cache: {last:?}")
}

/// Guest memory that is identity-mapped: the host address of a byte is its guest address.
///
/// T1's generated code dereferences guest addresses directly, so the buffer must never move:
/// it is allocated once and never resized.
pub struct GuestMem {
    bytes: Vec<u8>,
    base: u64,
}

impl GuestMem {
    /// An empty, identity-mapped test memory.
    pub fn new() -> GuestMem {
        GuestMem::with_size(MEM_SIZE)
    }

    /// An empty, identity-mapped test memory of `size` bytes.
    ///
    /// The dispatch tests need two code addresses a fixed distance apart, which can exceed
    /// [`MEM_SIZE`].
    pub fn with_size(size: usize) -> GuestMem {
        let bytes = vec![0u8; size];
        let base = bytes.as_ptr() as u64;
        GuestMem { bytes, base }
    }

    /// The host base address, which is also guest address zero of this memory.
    pub fn base(&self) -> u64 {
        self.base
    }

    /// The guest address of an offset.
    pub fn addr(&self, offset: usize) -> u64 {
        self.base + offset as u64
    }

    /// Place instruction words at an offset.
    pub fn install_words(&mut self, offset: usize, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            let at = offset + index * 4;
            self.bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }

    /// Place data bytes at an offset.
    pub fn install_bytes(&mut self, offset: usize, data: &[u8]) {
        self.bytes[offset..offset + data.len()].copy_from_slice(data);
    }

    /// A copy of the whole guest memory image, for differential comparisons.
    pub fn snapshot(&self) -> Vec<u8> {
        self.bytes.clone()
    }

    /// Restore a snapshot taken by [GuestMem::snapshot].
    pub fn restore(&mut self, image: &[u8]) {
        assert_eq!(image.len(), self.bytes.len(), "snapshot size mismatch");
        self.bytes.copy_from_slice(image);
    }

    fn offset_of(&self, addr: GuestAddr, len: usize) -> Result<usize, MemError> {
        let start = addr
            .checked_sub(self.base)
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or(MemError::new(addr, MemErrorKind::BadAddress))?;
        let end = start
            .checked_add(len)
            .ok_or(MemError::new(addr, MemErrorKind::Unmapped))?;
        if end > self.bytes.len() {
            return Err(MemError::new(addr, MemErrorKind::Unmapped));
        }
        Ok(start)
    }
}

impl Memory for GuestMem {
    fn read(&self, addr: GuestAddr, buf: &mut [u8]) -> Result<(), MemError> {
        let start = self.offset_of(addr, buf.len())?;
        buf.copy_from_slice(&self.bytes[start..start + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: GuestAddr, buf: &[u8]) -> Result<(), MemError> {
        let start = self.offset_of(addr, buf.len())?;
        self.bytes[start..start + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

/// What a run produced on both tiers.
pub struct Outcome {
    /// Architectural state after T0 ran the program.
    pub t0: CpuState,
    /// Architectural state after T1 ran the program.
    pub t1: CpuState,
    /// Guest memory image after the T0 run.
    pub mem0: Vec<u8>,
    /// Guest memory image after the T1 run.
    pub mem1: Vec<u8>,
    /// Whether T0 stopped on \`SVC\`.
    pub t0_syscall: bool,
    /// How T1's last block exited.
    pub t1_exit: BlockExit,
    /// Number of blocks T1 executed.
    pub blocks: usize,
    /// Whether the ABIFlags policy was used.
    pub abi_flags: bool,
    /// Translation counters for the T1 run.
    pub stats: rox_t1::T1Stats,
}

/// Run a guest program on T0 and T1 and return both results.
///
/// \`setup\` receives the base address of that run's guest memory, so tests can point registers
/// at data without depending on the heap address.
pub fn run(
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    flags_policy: FlagsPolicy,
) -> Outcome {
    run_with_config(
        words,
        data,
        setup,
        T1Config {
            flags_policy,
            ..T1Config::default()
        },
    )
}

/// Like run(), with an explicit T1 configuration (chaining on or off, block limit).
pub fn run_with_config(
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> Outcome {
    // One buffer for both runs, restored in between: both tiers must see the same guest
    // addresses, otherwise a test that keeps a guest pointer in a register (or in SP) would
    // compare absolute host addresses instead of architectural values.
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    mem.install_bytes(DATA_OFF, data);
    let initial = mem.bytes.clone();
    let mut t0 = setup(mem.base());
    t0.pc = mem.addr(CODE_OFF);
    let mut t0_syscall = false;
    let mut steps = 0;
    loop {
        match step(&mut t0, &mut mem) {
            Ok(()) => {}
            Err(Trap::Halt) => break,
            Err(Trap::Syscall { .. }) => {
                t0_syscall = true;
                break;
            }
            Err(other) => panic!("T0 trapped: {other:?}"),
        }
        steps += 1;
        assert!(steps < T0_LIMIT, "T0 did not halt");
    }
    let mem0 = mem.bytes.clone();
    mem.bytes.copy_from_slice(&initial);

    let mut t1 = setup(mem.base());
    t1.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config);
    let mut blocks = 0;
    let t1_exit = loop {
        let block = match jit.compile(&mut cache, &t1, &mem, t1.pc, Persona::baseline()) {
            Ok(block) => block,
            Err(error) => panic!("T1 refused a block at pc {:#x}: {error}", t1.pc),
        };
        let exit = jit.run_block(&block, &mut t1).expect("block runs");
        blocks += 1;
        assert!(blocks < T1_LIMIT, "T1 did not halt");
        if !exit.is_continue() {
            break exit;
        }
    };

    let stats = jit.stats();
    Outcome {
        t0,
        t1,
        mem0,
        mem1: mem.bytes.clone(),
        t0_syscall,
        t1_exit,
        blocks,
        abi_flags: config.flags_policy == FlagsPolicy::AbiFlags,
        stats,
    }
}

/// Compare every architecturally visible field and the guest memory image.
pub fn assert_same(label: &str, outcome: &Outcome) {
    for reg in 0..31 {
        assert_eq!(
            outcome.t0.x[reg], outcome.t1.x[reg],
            "{label}: x{reg} differs (T0 {:#x}, T1 {:#x})",
            outcome.t0.x[reg], outcome.t1.x[reg]
        );
    }
    assert_eq!(
        outcome.t0.sp, outcome.t1.sp,
        "{label}: sp differs (T0 {:#x}, T1 {:#x})",
        outcome.t0.sp, outcome.t1.sp
    );
    assert_eq!(
        outcome.t0.pc, outcome.t1.pc,
        "{label}: pc differs (T0 {:#x}, T1 {:#x})",
        outcome.t0.pc, outcome.t1.pc
    );
    if !outcome.abi_flags {
        assert_eq!(
            outcome.t0.nzcv, outcome.t1.nzcv,
            "{label}: nzcv differs (T0 {:#x}, T1 {:#x})",
            outcome.t0.nzcv, outcome.t1.nzcv
        );
    }
    assert_eq!(
        outcome.t0_syscall,
        matches!(outcome.t1_exit, BlockExit::Syscall { .. }),
        "{label}: T0 and T1 disagree about stopping on SVC"
    );
    assert_eq!(outcome.mem0, outcome.mem1, "{label}: guest memory differs");
}

/// Run a program under the default (strict) flag policy and assert T1 matches T0 exactly.
pub fn check(label: &str, words: &[u32], data: &[u8], setup: &dyn Fn(u64) -> CpuState) -> Outcome {
    check_with_config(label, words, data, setup, T1Config::default())
}

/// Run with an explicit configuration and assert that T1 matches T0 exactly.
pub fn check_with_config(
    label: &str,
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
    config: T1Config,
) -> Outcome {
    let outcome = run_with_config(words, data, setup, config);
    assert_same(label, &outcome);
    outcome
}

/// Run with chaining off: exactly one translated block per run_block call.
pub fn check_unchained(
    label: &str,
    words: &[u32],
    data: &[u8],
    setup: &dyn Fn(u64) -> CpuState,
) -> Outcome {
    check_with_config(
        label,
        words,
        data,
        setup,
        T1Config {
            chain: false,
            ..T1Config::default()
        },
    )
}
