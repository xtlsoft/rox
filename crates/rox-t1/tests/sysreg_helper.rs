//! The system-register helper ABI: a block containing `MRS`/`MSR` stays compiled.
//!
//! T1 cannot execute a system-register access itself: the value lives in the machine's register
//! file and a write has side effects only the machine model knows. This test proves the ABI that
//! removes the whole-block refusal instead: the translator emits the ordinary helper call, the
//! trampoline routes it to the caller's [rox_t1::SysRegThunk], and the thunk performs the access
//! on the caller's state. A test-local fake register file stands in for the machine model, so the
//! ABI is exercised without building one.
//!
//! The cases that matter are covered: a read, a write (which must also *end* the block so the
//! dispatcher can republish the regime the write installed), the "no thunk installed" path (the
//! template falls back to the single-instruction interpreter step, which traps for a fake
//! register, so the block reports [rox_t1::T1Error::HelperFault] rather than skipping the
//! access), and the kill switch that restores the whole-block refusal.

mod common;

use core::cell::RefCell;

use common::{CODE_OFF, GuestMem, new_cache};
use rox_a64::Persona;
use rox_state::CpuState;
use rox_t1::{BlockExit, SystemHooks, T1, T1Config, T1Error, TranslatedBlock};

/// The fake system-register space: `SYS #3, c3, C<index>, C0, #0`.
const FAKE_OP0: u32 = 3;
const FAKE_OP1: u32 = 3;
const FAKE_CRM: u32 = 0;
const FAKE_OP2: u32 = 0;

/// The register file the test's thunk reads and writes.
#[derive(Default)]
struct FakeFile {
    values: [u64; 8],
}

thread_local! {
    /// The file the thunk reaches. The ABI deliberately has no global, so the fake machine lives
    /// per test thread; the thunk itself only has the bridge context.
    static FILE: RefCell<FakeFile> = RefCell::new(FakeFile::default());
}

/// The fake register a word names, if it names one.
///
/// The `MRS`/`MSR` register operand is `op0` (one bit, biased by two), `op1` (three bits),
/// `CRn` and `CRm` (four bits each) and `op2` (three bits).
fn fake_register(word: u32) -> Option<usize> {
    let op0 = 2 + ((word >> 19) & 1);
    let op1 = (word >> 16) & 7;
    let crn = (word >> 12) & 0xf;
    let crm = (word >> 8) & 0xf;
    let op2 = (word >> 5) & 7;
    if (op0, op1, crm, op2) != (FAKE_OP0, FAKE_OP1, FAKE_CRM, FAKE_OP2) {
        return None;
    }
    usize::try_from(crn & 7).ok()
}

/// The test's machine model: a flat register file, with index 7 reserved as "unhandled".
unsafe extern "sysv64" fn fake_sysreg(
    state: *mut CpuState,
    _ctx: *mut (),
    pc: u64,
    word: u32,
) -> u64 {
    let Some(index) = fake_register(word) else {
        return 1;
    };
    if index == 7 {
        // The caller's model does not implement it: the block must report a helper fault.
        return 1;
    }
    // SAFETY: the trampoline passes the block's own `CpuState` pointer, exclusively borrowed for
    // the duration of the call.
    let state = unsafe { &mut *state };
    // Bit 21 is the MRS L bit.
    let read = word & 0x0020_0000 != 0;
    let rt = (word & 31) as u8;
    FILE.with(|file| {
        let mut file = file.borrow_mut();
        if read {
            if rt != 31 {
                state.set_xr(rt, file.values[index]);
            }
        } else {
            file.values[index] = state.xr(rt);
        }
    });
    state.pc = pc.wrapping_add(4);
    0
}

/// `MRS Xt, SYS #3, c3, C<index>, C0, #0`.
fn mrs_word(index: u32, rt: u32) -> u32 {
    0xD530_0000
        | ((FAKE_OP0 - 2) << 19)
        | (FAKE_OP1 << 16)
        | (index << 12)
        | (FAKE_CRM << 8)
        | (FAKE_OP2 << 5)
        | rt
}

/// `MSR SYS #3, c3, C<index>, C0, #0, Xt` (the same word with the MRS L bit clear).
fn msr_word(index: u32, rt: u32) -> u32 {
    mrs_word(index, rt) & !0x0020_0000
}

const fn hlt() -> u32 {
    0xd440_0000
}

/// The exclusive entry these blocks never take: they contain no exclusive access.
unsafe extern "sysv64" fn no_exclusive(
    _state: *mut CpuState,
    _ctx: *mut (),
    _pc: u64,
    _word: u32,
) -> u64 {
    1
}

/// The memory operation these blocks never take: they contain no load/store.
unsafe extern "sysv64" fn no_memory(
    _mem: *mut (),
    _va: u64,
    _request: u64,
    _payload: *mut u64,
) -> u64 {
    1
}

/// A memory handle the templates never reach.
struct NoMemory;

impl rox_mem::Memory for NoMemory {
    fn read(&self, addr: rox_mem::GuestAddr, _buf: &mut [u8]) -> Result<(), rox_mem::MemError> {
        Err(rox_mem::MemError::new(
            addr,
            rox_mem::MemErrorKind::Unmapped,
        ))
    }

    fn write(&mut self, addr: rox_mem::GuestAddr, _buf: &[u8]) -> Result<(), rox_mem::MemError> {
        Err(rox_mem::MemError::new(
            addr,
            rox_mem::MemErrorKind::Unmapped,
        ))
    }
}

/// A system translator with the retired counter and the register helper live.
fn config(helper_sysreg: bool) -> T1Config {
    T1Config {
        system_mem: true,
        system_mem_native: false,
        helper_calls: true,
        helper_sysreg,
        count_retired: true,
        ..T1Config::default()
    }
}

/// A non-null context: the ABI's installed switch is the context pointer, and this thunk does
/// not read it.
fn token() -> *mut () {
    core::ptr::null_mut::<u8>().wrapping_add(1) as *mut ()
}

fn hooks() -> SystemHooks {
    SystemHooks {
        memory_op: no_memory,
        sysreg: fake_sysreg,
        sysreg_ctx: token(),
        exclusive: no_exclusive,
        exclusive_ctx: core::ptr::null_mut(),
        retired: core::ptr::null_mut(),
    }
}

fn setup(words: &[u32]) -> (GuestMem, CpuState, T1, rox_cache::Cache) {
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, words);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    for reg in 0..8usize {
        state.x[reg] = 0x1000 + reg as u64;
    }
    (mem, state, T1::new(config(true)), new_cache())
}

/// Compile and run one dispatch: one block, exactly as the dispatcher does.
fn dispatch(
    jit: &mut T1,
    cache: &mut rox_cache::Cache,
    mem: &GuestMem,
    state: &mut CpuState,
    hooks: SystemHooks,
) -> (TranslatedBlock, rox_t1::SystemRun) {
    let block = jit
        .compile(cache, state, mem, state.pc, Persona::baseline())
        .expect("the block compiles");
    let run = jit.run_block_system(&block, state, &mut NoMemory, hooks, u64::MAX);
    (block, run)
}

/// A read and a write both execute through the thunk, and the write ends the block.
#[test]
fn mrs_and_msr_run_through_the_thunk() {
    FILE.with(|file| {
        let mut file = file.borrow_mut();
        file.values[0] = 0xdead_beef;
        file.values[2] = 0;
    });
    // mrs x0, fake0 ; msr fake2, x1 ; mrs x3, fake2 ; hlt
    let words = [mrs_word(0, 0), msr_word(2, 1), mrs_word(2, 3), hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;

    // The read stays inside the block and the write ends it: one block covers both, which is
    // exactly the contract (a read needs no republish, a write does).
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, hooks());
    assert_eq!(
        block.guest_bytes, 8,
        "the read and the write are one block, ending at the write"
    );
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 8)));
    assert_eq!(state.x[0], 0xdead_beef, "the read went through the thunk");
    assert_eq!(state.pc, start + 8);
    FILE.with(|file| assert_eq!(file.borrow().values[2], state.x[1]));

    // The trailing read continues and the halt ends the block.
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, hooks());
    assert_eq!(block.guest_bytes, 8, "the read and the halt are one block");
    assert!(matches!(run.exit, Ok(BlockExit::Stop { .. })));
    assert_eq!(state.x[3], state.x[1], "the written value reads back");
}

/// Without the switch the translator keeps the whole-block refusal.
#[test]
fn the_kill_switch_restores_the_refusal() {
    let words = [mrs_word(0, 0), hlt()];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config(false));
    let used = cache.used();
    let error = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect_err("the block is refused");
    assert!(
        matches!(error, T1Error::Unsupported { .. }),
        "expected Unsupported, got {error:?}"
    );
    assert_eq!(cache.used(), used, "a refused block allocates nothing");
}

/// With the template live but no thunk installed, the access faults instead of being skipped.
#[test]
fn a_missing_thunk_is_a_helper_fault() {
    let words = [mrs_word(0, 0), hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    let (_block, run) = dispatch(
        &mut jit,
        &mut cache,
        &mem,
        &mut state,
        SystemHooks::memory_only(no_memory),
    );
    assert!(
        matches!(run.exit, Err(T1Error::HelperFault { pc, .. }) if pc == start),
        "expected a helper fault at {start:#x}, got {:?}",
        run.exit
    );
    assert_eq!(state.pc, start, "a fault leaves the PC on the instruction");
}

/// A thunk that reports "not handled" takes the same fault path.
#[test]
fn an_unhandled_register_is_a_helper_fault() {
    let words = [mrs_word(7, 0), hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    let (_block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, hooks());
    assert!(matches!(run.exit, Err(T1Error::HelperFault { pc, .. }) if pc == start));
    assert_eq!(state.pc, start);
}

/// The system-instruction words the machine-model thunk understands.
const ISB: u32 = 0xD503_3FDF;
const DMB_ISH: u32 = 0xD503_3BBF;
const WFI: u32 = 0xD503_207F;
/// `TLBI VMALLE1`: `SYS #0, C8, C7, #0`. `rox-a64` reports this encoding as unallocated.
const TLBI_VMALLE1: u32 = 0xD508_871F;
/// `IC IVAU, X0`.
const IC_IVAU_X0: u32 = 0xD50B_7520;
/// `DC ZVA, X0`.
const DC_ZVA_X0: u32 = 0xD50B_7420;
/// `PRFM PSTL1STRM, [X0]`: a prefetch, which `rox-a64` reports as unallocated.
const PRFM_X0: u32 = 0xF980_0050;
/// `MSR DAIFSet, #3`: the fixed PSTATE mask encoding, also unallocated in `rox-a64`.
const DAIFSET_3: u32 = 0xD503_43DF;
/// `MSR DAIFClr, #3`.
const DAIFCLR_3: u32 = 0xD503_43FF;

thread_local! {
    /// The system instructions the machine-model thunk executed, in order.
    static EXECUTED: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// The machine-model thunk for the barrier/TLBI/cache/wait family: it accepts exactly the
/// words this test names, records them and advances the PC, which is what the system
/// dispatcher's own entry point does for the same instructions.
unsafe extern "sysv64" fn fake_machine(
    state: *mut CpuState,
    _ctx: *mut (),
    pc: u64,
    word: u32,
) -> u64 {
    let barrier = word == ISB || word == DMB_ISH || word == 0xD503_3F5F;
    let wait = matches!(word, 0xD503_207F | 0xD503_205F);
    let tlbi = word & 0xFFF8_F000 == 0xD508_8000;
    let cache = word & 0xFFFF_F000 == 0xD50B_7000 || word & 0xFFFF_F000 == 0xD508_7000;
    let prefetch = word & 0xFFC0_0000 == 0xF980_0000;
    let daif = word & 0xFFFF_F0FF == 0xD503_40FF || word & 0xFFFF_F0FF == 0xD503_40DF;
    if !(barrier || wait || tlbi || cache || prefetch || daif) {
        return 1;
    }
    EXECUTED.with(|executed| executed.borrow_mut().push(word));
    // SAFETY: the trampoline passes the block's own `CpuState` pointer, exclusively borrowed for
    // the duration of the call.
    let state = unsafe { &mut *state };
    state.pc = pc.wrapping_add(4);
    0
}

fn machine_hooks() -> SystemHooks {
    SystemHooks {
        memory_op: no_memory,
        sysreg: fake_machine,
        sysreg_ctx: token(),
        exclusive: no_exclusive,
        exclusive_ctx: core::ptr::null_mut(),
        retired: core::ptr::null_mut(),
    }
}

fn executed() -> Vec<u32> {
    EXECUTED.with(|executed| {
        let words = executed.borrow().clone();
        executed.borrow_mut().clear();
        words
    })
}

/// `DSB`/`DMB` are no-ops inside the block and `ISB` ends it: the ISB has to reach the
/// dispatcher so the regime the preceding writes installed is republished before the next
/// instruction.
#[test]
fn barriers_stay_in_the_block_and_isb_ends_it() {
    let words = [
        DMB_ISH,
        0xD280_0020, // movz x0, #1
        ISB,
        hlt(),
    ];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(
        block.guest_bytes, 12,
        "the DMB, the mov and the ISB are one block, ending at the ISB"
    );
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 12)));
    assert_eq!(state.x[0], 1, "the native mov between the barriers ran");
    assert_eq!(
        executed(),
        vec![DMB_ISH, ISB],
        "both barriers took the thunk"
    );
}

/// The machine-turn exit is not a chain site: a successor must not run before the dispatcher
/// applied the ISB's regime republish.
#[test]
fn a_machine_turn_block_emits_no_chain_site() {
    let words = [ISB, 0xD280_0020, hlt()];
    let mut mem = GuestMem::new();
    mem.install_words(CODE_OFF, &words);
    let mut state = CpuState::new();
    state.pc = mem.addr(CODE_OFF);
    let mut cache = new_cache();
    let mut jit = T1::new(config(true));
    let before = jit.chain_stats().sites;
    let block = jit
        .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
        .expect("the ISB block compiles");
    assert_eq!(block.guest_bytes, 4);
    assert_eq!(
        jit.chain_stats().sites,
        before,
        "a block ending on a machine turn must not patch a chained successor"
    );
}

/// `WFI`/`WFE` end the block and run through the machine model, which is where the scheduler
/// yield is requested.
#[test]
fn wait_instruction_ends_the_block() {
    let words = [WFI, 0xD280_0020, hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(block.guest_bytes, 4, "the wait ends the block");
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 4)));
    assert_eq!(state.pc, start + 4, "the instruction retired past itself");
    assert_eq!(executed(), vec![WFI]);
}

/// `TLBI` encodes as an unallocated word in `rox-a64`; the encoding space itself is what the
/// translator recognises, so the block still compiles and the invalidation reaches the machine.
#[test]
fn tlbi_is_recognised_by_its_encoding() {
    let words = [TLBI_VMALLE1, 0xD280_0020, hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(block.guest_bytes, 4, "the TLBI ends the block");
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 4)));
    assert_eq!(executed(), vec![TLBI_VMALLE1]);
}

/// Cache maintenance takes the same path: `IC IVAU` ends the block (the dispatcher checks the
/// published line against translated code) while `DC ZVA` is an ordinary zeroing store and
/// stays inside it.
#[test]
fn cache_maintenance_runs_through_the_thunk() {
    let words = [IC_IVAU_X0, 0xD280_0020, hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(block.guest_bytes, 4, "an IC IVAU ends the block");
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 4)));
    assert_eq!(executed(), vec![IC_IVAU_X0]);

    let words = [DC_ZVA_X0, 0xD280_0020, hlt()];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(
        block.guest_bytes, 12,
        "a DC ZVA is a store and does not split the block"
    );
    assert!(
        matches!(run.exit, Ok(BlockExit::Stop { .. })),
        "the block runs on to the HLT: {:?}",
        run.exit
    );
    assert_eq!(executed(), vec![DC_ZVA_X0]);
}

/// A prefetch is a pure hint and stays inside the block; `MSR DAIFSet/DAIFClr, #imm4` changes
/// the machine's PSTATE mask, so it takes the thunk and ends the block for the republish.
#[test]
fn prefetch_stays_in_the_block_and_daif_immediate_ends_it() {
    let words = [
        PRFM_X0,
        0xD280_0020, // movz x0, #1
        DAIFSET_3,
        0xD280_0041, // movz x1, #2
        DAIFCLR_3,
        hlt(),
    ];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    executed();
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(
        block.guest_bytes, 12,
        "the prefetch and the mov stay in the block, which ends on the DAIFSet"
    );
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 12)));
    assert_eq!(state.x[0], 1, "the native mov between the hints ran");
    assert_eq!(
        executed(),
        vec![DAIFSET_3],
        "the prefetch is a decoded no-op; the DAIF write took the thunk"
    );

    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, machine_hooks());
    assert_eq!(
        block.guest_bytes, 8,
        "the mov and the DAIFClr are one block, ending at the clear"
    );
    assert_eq!(run.exit, Ok(BlockExit::NextPc(start + 20)));
    assert_eq!(state.x[1], 2);
    assert_eq!(executed(), vec![DAIFCLR_3]);
}

thread_local! {
    /// The exclusive words the machine-model thunk executed, in order.
    static EXCLUSIVE: RefCell<Vec<u32>> = const { RefCell::new(Vec::new()) };
}

/// A machine-model exclusive thunk: records the word and retires it. The real dispatcher
/// executes the access against its monitor; this test only proves T1 stays in the block and
/// routes the instruction to the right ABI entry.
unsafe extern "sysv64" fn fake_exclusive(
    state: *mut CpuState,
    _ctx: *mut (),
    pc: u64,
    word: u32,
) -> u64 {
    EXCLUSIVE.with(|executed| executed.borrow_mut().push(word));
    // SAFETY: the trampoline passes the block's own `CpuState` pointer, exclusively borrowed.
    let state = unsafe { &mut *state };
    state.pc = pc.wrapping_add(4);
    0
}

fn exclusive_hooks() -> SystemHooks {
    SystemHooks {
        memory_op: no_memory,
        sysreg: fake_sysreg,
        sysreg_ctx: token(),
        exclusive: fake_exclusive,
        exclusive_ctx: token(),
        retired: core::ptr::null_mut(),
    }
}

/// Single and pair exclusives are covered by the helper class: the block compiles, both
/// instructions reach [rox_t1::ExclusiveThunk], and the block runs on to its halt.
#[test]
fn exclusive_load_store_runs_through_the_thunk() {
    // ldxr ; stxr ; ldxp ; stxp ; clrex ; hlt
    let words = [
        0xC85F_7C20, // ldxr x0, [x1]
        0xC802_7C20, // stxr w2, x0, [x1]
        0xC87F_0C23, // ldxp x3, x4, [x1]
        0xC825_0C23, // stxp w5, x3, x4, [x1]
        0xD503_3F5F, // clrex
        hlt(),
    ];
    let (mem, mut state, mut jit, mut cache) = setup(&words);
    let start = state.pc;
    EXCLUSIVE.with(|executed| executed.borrow_mut().clear());
    let (block, run) = dispatch(&mut jit, &mut cache, &mem, &mut state, exclusive_hooks());
    assert_eq!(
        block.guest_bytes, 24,
        "all four exclusives, the CLREX and the halt are one block"
    );
    assert!(
        matches!(run.exit, Ok(BlockExit::Stop { .. })),
        "{:?}",
        run.exit
    );
    // The halt is in the block but does not retire, so the PC stays on it.
    assert_eq!(state.pc, start + 20);
    let executed = EXCLUSIVE.with(|executed| executed.borrow().clone());
    assert_eq!(executed, words[..5].to_vec());
}

/// The kill switch restores the whole-block refusal for the whole family.
#[test]
fn the_family_keeps_the_refusal_with_the_kill_switch() {
    for word in [
        ISB,
        WFI,
        TLBI_VMALLE1,
        IC_IVAU_X0,
        DC_ZVA_X0,
        DAIFSET_3,
        0xD503_3F5F, // clrex
    ] {
        let words = [word, hlt()];
        let mut mem = GuestMem::new();
        mem.install_words(CODE_OFF, &words);
        let mut state = CpuState::new();
        state.pc = mem.addr(CODE_OFF);
        let mut cache = new_cache();
        let mut jit = T1::new(config(false));
        let error = jit
            .compile(&mut cache, &state, &mem, state.pc, Persona::baseline())
            .expect_err("the block is refused");
        assert!(
            matches!(error, T1Error::Unsupported { .. }),
            "{word:#x}: {error:?}"
        );
    }
}
