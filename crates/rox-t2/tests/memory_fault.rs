//! Guarded T2 memory accesses: an unmapped guest page becomes an architectural data abort.
//!
//! A region compiled with a [MemoryGuard] probes every ordinary load and store through the
//! guest memory map before touching the host address. A missing page takes a cold recovery
//! exit that materialises the access's recovery map, writes the faulting guest PC to
//! `state.pc`, and reports [GuardedExit::DataAbort]; the dispatcher can then run that one
//! instruction in T0 and report the abort architecturally. These tests pin down:
//!
//! * scalar, 16-byte and helper memory faults, including a hole between mapped pages and a
//!   read-only page a store must not write;
//! * the recovery map's pre-fault register values, on both register allocators;
//! * mapped accesses still execute normally, and unguarded code is byte-for-byte unaffected;
//! * guarded compilations probe atomics and exclusives like any other access;
//! * the pass pipeline keeps recovery maps verifiable and executable;
//! * the measured cost of the probe path (printed, with a loose sanity bound).

mod common;

use std::time::{Duration, Instant};

use common::*;
use rox_a64::Persona;
use rox_interp::Trap;
use rox_ir::{Builder, Function, InstKind, LiveSet, MemAttrs, StateEntry, StateKey, Type};
use rox_mem::{FlatMemory, MemError, MemErrorKind, Memory};
use rox_state::CpuState;
use rox_t2::backend::{
    AllocKind, BackendConfig, CompiledExit, CompiledFunction, CompiledRunner, ExitReason,
    GuardedExit, compile_function,
};
use rox_t2::guard::MemoryGuard;
use rox_t2::lifter::{LiftedRegion, RegionConfig, lift_region};

const ALLOCATORS: [AllocKind; 2] = [AllocKind::StackSlots, AllocKind::LinearScan];
const PAGE: usize = 4096;

// ---------------------------------------------------------------------------
// A guest address space with holes and read-only pages
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Mapped,
    ReadOnly,
    Unmapped,
}

/// A flat backing allocation with a page-granular logical map.
///
/// The bytes exist for every page so an out-of-range generated access would still be a host
/// read; only the map decides what is architecturally mapped. That is exactly the job of the
/// runtime's [Memory] object, and it makes a hole between two mapped pages testable.
struct PagedMemory {
    bytes: Vec<u8>,
    pages: Vec<Page>,
}

impl PagedMemory {
    fn new(pages: &[Page]) -> Self {
        PagedMemory {
            bytes: vec![0u8; pages.len() * PAGE],
            pages: pages.to_vec(),
        }
    }

    fn page(&self, addr: u64) -> Option<Page> {
        self.pages.get((addr as usize) / PAGE).copied()
    }

    fn check(&self, addr: u64, len: usize, write: bool) -> Result<(), MemError> {
        let Some(end) = addr.checked_add(len.saturating_sub(1) as u64) else {
            return Err(MemError::new(addr, MemErrorKind::BadAddress));
        };
        let mut at = addr;
        loop {
            match self.page(at) {
                Some(Page::Mapped) => {}
                Some(Page::ReadOnly) if !write => {}
                Some(Page::ReadOnly) | None => {
                    return Err(MemError::new(at, MemErrorKind::Unmapped));
                }
                Some(Page::Unmapped) => {
                    return Err(MemError::new(at, MemErrorKind::Unmapped));
                }
            }
            if at >= end {
                return Ok(());
            }
            at = (at / PAGE as u64 + 1) * PAGE as u64;
        }
    }
}

impl Memory for PagedMemory {
    fn read(&self, addr: u64, buf: &mut [u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), false)?;
        let start = addr as usize;
        buf.copy_from_slice(&self.bytes[start..start + buf.len()]);
        Ok(())
    }

    fn write(&mut self, addr: u64, buf: &[u8]) -> Result<(), MemError> {
        self.check(addr, buf.len(), true)?;
        let start = addr as usize;
        self.bytes[start..start + buf.len()].copy_from_slice(buf);
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// IR builders
// ---------------------------------------------------------------------------

/// `x1 = load [x0]`, with `x2 = x2 + 1` live at the fault.
fn scalar_load_function(size: u8, signed: bool, ty: Type, guest_pc: u64) -> Function {
    let mut b = Builder::new("guarded-load", LiveSet::empty(), &[]);
    let addr = b.get_state(StateKey::Reg(0)).unwrap();
    let live = b.get_state(StateKey::Reg(2)).unwrap();
    let one = b.constant_int(Type::I64, 1).unwrap();
    let live = b.binary(rox_ir::BinOp::Add, live, one).unwrap();
    let recovery = b.recovery_map_with(
        guest_pc,
        vec![
            StateEntry::value(StateKey::Reg(2), live),
            StateEntry::home(StateKey::Reg(0)),
        ],
    );
    let mut attrs = MemAttrs::new(size, recovery);
    if signed {
        attrs = attrs.signed();
    }
    let value = b.load(ty, addr, attrs).unwrap();
    b.set_state(StateKey::Reg(1), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

/// `store [x0], x1`, with `x2 = x2 + 1` live at the fault.
fn scalar_store_function(size: u8, guest_pc: u64) -> Function {
    let mut b = Builder::new("guarded-store", LiveSet::empty(), &[]);
    let addr = b.get_state(StateKey::Reg(0)).unwrap();
    let value = b.get_state(StateKey::Reg(1)).unwrap();
    let live = b.get_state(StateKey::Reg(2)).unwrap();
    let one = b.constant_int(Type::I64, 1).unwrap();
    let live = b.binary(rox_ir::BinOp::Add, live, one).unwrap();
    let recovery = b.recovery_map_with(guest_pc, vec![StateEntry::value(StateKey::Reg(2), live)]);
    b.store(addr, value, MemAttrs::new(size, recovery)).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

/// `v1 = load 16 [x0]`.
fn wide_load_function(guest_pc: u64) -> Function {
    let mut b = Builder::new("guarded-wide-load", LiveSet::empty(), &[]);
    let addr = b.get_state(StateKey::Reg(0)).unwrap();
    let recovery = b.recovery_map(guest_pc);
    let value = b
        .load(Type::I128, addr, MemAttrs::new(16, recovery))
        .unwrap();
    b.set_state(StateKey::V(1), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

/// `store 16 [x0], v1`.
fn wide_store_function(guest_pc: u64) -> Function {
    let mut b = Builder::new("guarded-wide-store", LiveSet::empty(), &[]);
    let addr = b.get_state(StateKey::Reg(0)).unwrap();
    let value = b.get_state(StateKey::V(1)).unwrap();
    let recovery = b.recovery_map(guest_pc);
    b.store(addr, value, MemAttrs::new(16, recovery)).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

fn exclusive_function() -> Function {
    let mut b = Builder::new("exclusive", LiveSet::empty(), &[]);
    let addr = b.get_state(StateKey::Reg(0)).unwrap();
    let recovery = b.recovery_map(0x1000);
    let value = b.exclusive_load(addr, MemAttrs::new(8, recovery)).unwrap();
    b.set_state(StateKey::Reg(1), value).unwrap();
    let state = b.state_map(Vec::new());
    b.unreachable(state).unwrap();
    let function = b.finish();
    function.verify().unwrap();
    function
}

// ---------------------------------------------------------------------------
// Running
// ---------------------------------------------------------------------------

struct GuardedRun {
    exit: GuardedExit,
    compiled: CompiledFunction,
}

impl GuardedRun {
    fn site(&self) -> &CompiledExit {
        &self.compiled.exits[self.exit.site() as usize]
    }
}

fn compile_guarded(function: &Function, kind: AllocKind, guard: &MemoryGuard) -> CompiledFunction {
    let config = BackendConfig::default()
        .with_alloc(kind)
        .with_memory_guard(guard);
    compile_function(function, &config)
        .unwrap_or_else(|error| panic!("{} guarded compile failed: {error}", kind.name()))
}

fn run_guarded(
    function: &Function,
    kind: AllocKind,
    state: &mut CpuState,
    memory: &mut PagedMemory,
) -> GuardedRun {
    let base = memory.bytes.as_mut_ptr();
    let guard = MemoryGuard::new(memory);
    let compiled = compile_guarded(function, kind, &guard);
    assert!(
        compiled.guarded,
        "{}: compiled without a guard",
        kind.name()
    );
    let runner = CompiledRunner::new(&compiled).expect("runner");
    // SAFETY: `state` and `base` outlive the call; `memory` is not borrowed mutably while the
    // guard runs, and the guard itself is alive in this frame.
    let exit = unsafe { runner.run_raw_guarded(state as *mut CpuState, base) };
    GuardedRun { exit, compiled }
}

fn seed(address: u64) -> CpuState {
    let mut state = CpuState::new();
    state.x[0] = address;
    state.x[2] = 100;
    state.pc = 0x1000;
    state
}

// ---------------------------------------------------------------------------
// Scalar loads and stores
// ---------------------------------------------------------------------------

#[test]
fn scalar_load_of_an_unmapped_page_is_a_data_abort() {
    for kind in ALLOCATORS {
        let function = scalar_load_function(8, false, Type::I64, 0x1000);
        let mut memory = PagedMemory::new(&[Page::Mapped, Page::Unmapped]);
        let mut state = seed(0x1000);
        state.x[1] = 0xfeed;
        let run = run_guarded(&function, kind, &mut state, &mut memory);
        assert!(
            run.exit.is_data_abort(),
            "{}: expected a data abort, got {:?}",
            kind.name(),
            run.exit
        );
        let site = run.site();
        assert_eq!(site.pc, Some(0x1000), "{}: fault pc", kind.name());
        assert!(
            site.recovery.is_some(),
            "{}: the fault site names its recovery map",
            kind.name()
        );
        assert_eq!(
            state.pc,
            0x1000,
            "{}: state.pc is the faulting insn",
            kind.name()
        );
        assert_eq!(state.x[1], 0xfeed, "{}: no load writeback", kind.name());
        assert_eq!(state.x[2], 101, "{}: recovery map value", kind.name());
        assert_eq!(state.x[0], 0x1000, "{}: home entry preserved", kind.name());
    }
}

#[test]
fn scalar_store_to_an_unmapped_page_is_a_data_abort() {
    for kind in ALLOCATORS {
        let function = scalar_store_function(8, 0x1000);
        let mut memory = PagedMemory::new(&[Page::Mapped, Page::Unmapped]);
        memory.bytes[0x1000..0x1008].copy_from_slice(&[0x5a; 8]);
        let mut state = seed(0x1000);
        state.x[1] = 0xaabb_ccdd_eeff_0011;
        let run = run_guarded(&function, kind, &mut state, &mut memory);
        assert!(run.exit.is_data_abort(), "{}", kind.name());
        assert_eq!(run.site().pc, Some(0x1000), "{}", kind.name());
        assert_eq!(state.x[2], 101, "{}: recovery map value", kind.name());
        assert_eq!(
            state.x[1],
            0xaabb_ccdd_eeff_0011,
            "{}: x1 untouched",
            kind.name()
        );
        assert_eq!(
            &memory.bytes[0x1000..0x1008],
            &[0x5a; 8],
            "{}: the store must not reach the unmapped page",
            kind.name()
        );
    }
}

#[test]
fn a_mapped_access_still_executes_and_a_hole_is_only_a_fault_inside_it() {
    for kind in ALLOCATORS {
        // Page 0 and page 2 are mapped, page 1 is a hole: a probe that only bounds-checks the
        // whole allocation would wrongly accept 0x1000.
        let pages = [Page::Mapped, Page::Unmapped, Page::Mapped];
        let function = scalar_load_function(8, false, Type::I64, 0x1000);
        for (address, abort) in [(0x0800u64, false), (0x1000, true), (0x2000, false)] {
            let mut memory = PagedMemory::new(&pages);
            memory.bytes[0x0800..0x0808].copy_from_slice(&0x1234_5678_9abc_def0u64.to_le_bytes());
            memory.bytes[0x2000..0x2008].copy_from_slice(&0x0fed_cba9_8765_4321u64.to_le_bytes());
            let mut state = seed(address);
            let run = run_guarded(&function, kind, &mut state, &mut memory);
            if abort {
                assert!(run.exit.is_data_abort(), "{} at {address:#x}", kind.name());
                assert_eq!(
                    state.x[1],
                    0,
                    "{} at {address:#x}: no writeback",
                    kind.name()
                );
            } else {
                assert!(!run.exit.is_data_abort(), "{} at {address:#x}", kind.name());
                let expected = u64::from_le_bytes(
                    memory.bytes[address as usize..address as usize + 8]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(state.x[1], expected, "{} at {address:#x}", kind.name());
            }
        }
    }
}

#[test]
fn a_store_to_a_read_only_page_is_a_data_abort() {
    for kind in ALLOCATORS {
        let pages = [Page::Mapped, Page::ReadOnly];
        let function = scalar_store_function(8, 0x2000);
        let mut memory = PagedMemory::new(&pages);
        memory.bytes[0x1000..0x1008].copy_from_slice(&[0x11; 8]);
        let mut state = seed(0x1000);
        state.x[1] = 0x2222_3333_4444_5555;
        let run = run_guarded(&function, kind, &mut state, &mut memory);
        assert!(run.exit.is_data_abort(), "{}: read-only store", kind.name());
        assert_eq!(
            &memory.bytes[0x1000..0x1008],
            &[0x11; 8],
            "{}: the probe must not leave a write",
            kind.name()
        );
    }
}

// ---------------------------------------------------------------------------
// 16-byte (vector) loads and stores, including a guard-page boundary
// ---------------------------------------------------------------------------

#[test]
fn wide_load_and_store_crossing_a_guard_page_are_data_aborts() {
    for kind in ALLOCATORS {
        for (address, abort) in [
            (0x0800u64, false),
            (0x0ff0, false),
            (0x0ff8, true),
            (0x1000, true),
        ] {
            // Page 0 is mapped, page 1 is the guard page.
            let pages = [Page::Mapped, Page::Unmapped];
            let mut memory = PagedMemory::new(&pages);
            for (index, byte) in memory.bytes[0x0800..0x1000].iter_mut().enumerate() {
                *byte = (index as u8).wrapping_mul(3).wrapping_add(1);
            }
            let load = wide_load_function(0x1000);
            let mut state = seed(address);
            state.set_vr(1, 0xdead_beef);
            let run = run_guarded(&load, kind, &mut state, &mut memory);
            if abort {
                assert!(
                    run.exit.is_data_abort(),
                    "{} 16-byte load at {address:#x}: expected abort",
                    kind.name()
                );
                assert_eq!(state.pc, 0x1000, "{}: fault pc", kind.name());
            } else {
                assert!(!run.exit.is_data_abort(), "{} at {address:#x}", kind.name());
                let expected = u128::from_le_bytes(
                    memory.bytes[address as usize..address as usize + 16]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(state.vr(1), expected, "{} at {address:#x}", kind.name());
            }

            let store = wide_store_function(0x1000);
            let mut state = seed(address);
            state.set_vr(1, 0x0123_4567_89ab_cdef_0011_2233_4455_6677);
            let before = memory.bytes.clone();
            let run = run_guarded(&store, kind, &mut state, &mut memory);
            if abort {
                assert!(
                    run.exit.is_data_abort(),
                    "{} 16-byte store at {address:#x}: expected abort",
                    kind.name()
                );
                assert_eq!(
                    memory.bytes,
                    before,
                    "{}: store must not write",
                    kind.name()
                );
            } else {
                assert!(!run.exit.is_data_abort(), "{} at {address:#x}", kind.name());
                let stored = u128::from_le_bytes(
                    memory.bytes[address as usize..address as usize + 16]
                        .try_into()
                        .unwrap(),
                );
                assert_eq!(stored, state.vr(1), "{} at {address:#x}", kind.name());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helper memory: an SVE load faults through the interpreter
// ---------------------------------------------------------------------------

fn ptrue_word(size: rox_a64::SveSize, pd: u32, pattern: u32) -> u32 {
    0x2518_E000 | (size.log2_bytes() << 22) | (pattern << 5) | pd
}

fn ldst_imm_word(store: bool, pg: u32, rn: u32, zt: u32) -> u32 {
    (0xA540 << 16)
        | if store { 0x4000_0000 } else { 0 }
        | if store { 0xE000 } else { 0xA000 }
        | (pg << 10)
        | (rn << 5)
        | zt
}

fn helper_memory_region() -> (LiftedRegion, FlatMemory) {
    // LD1W z0.S, p0/z, [x1] as the whole block, then an out-of-region SVC.
    let words = [
        ptrue_word(rox_a64::SveSize::S, 0, 0b11111),
        ldst_imm_word(false, 0, 1, 0),
        0xD400_0001, // svc #0
    ];
    let mut memory = FlatMemory::new(2 * PAGE);
    for (index, word) in words.iter().enumerate() {
        memory.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
    let region = lift_region(&memory, CODE, Persona::MAX, RegionConfig::default()).unwrap();
    (region, memory)
}

#[test]
fn helper_memory_fault_returns_an_architectural_abort_instead_of_sigsegv() {
    for kind in ALLOCATORS {
        let (region, mut flat) = helper_memory_region();
        let base = flat.bytes.as_mut_ptr();
        let mut guard = MemoryGuard::new(&mut flat);
        let config = BackendConfig::from_lifted_region(&region)
            .with_alloc(kind)
            .with_memory_guard(&guard);
        let compiled = compile_function(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = CpuState::new();
        state.pc = CODE;
        // x1 is one past the mapped slice: the helper's interpreter step must trap.
        state.x[1] = 2 * PAGE as u64;
        // SAFETY: the state, base and guard outlive the call and are not otherwise borrowed.
        let exit = unsafe { runner.run_raw_guarded(&mut state, base) };
        // A helper fault keeps the existing unbound dispatch exit: the dispatcher re-executes
        // exactly the SVE instruction in T0.
        match exit {
            GuardedExit::Exit(exit) => {
                assert_eq!(exit.reason, ExitReason::Dispatch, "{}", kind.name());
                let site = &compiled.exits[exit.site as usize];
                assert_eq!(site.pc, None, "{}: unbound helper fault exit", kind.name());
            }
            other => panic!(
                "{}: helper fault must not abort in the region: {other:?}",
                kind.name()
            ),
        }

        // The T0 fallback reports the architectural fault.
        let mut t0 = CpuState::new();
        t0.pc = CODE;
        t0.x[1] = 2 * PAGE as u64;
        // PTRUE sets p0, then the LD1W is the instruction that faults.
        rox_interp::step_with(&mut t0, &mut flat, &Persona::MAX).expect("ptrue");
        let trap =
            rox_interp::step_with(&mut t0, &mut flat, &Persona::MAX).expect_err("T0 must fault");
        assert!(matches!(trap, Trap::MemoryFault { .. }), "{trap:?}");
        // Keep the guard alive across the T0 run so the borrow checker sees the same scope.
        let _ = &mut guard;
    }
}

#[test]
fn helper_memory_on_a_mapped_page_executes() {
    for kind in ALLOCATORS {
        let (region, mut flat) = helper_memory_region();
        for index in 0..16u64 {
            flat.bytes[index as usize] = index as u8 + 1;
        }
        let base = flat.bytes.as_mut_ptr();
        let guard = MemoryGuard::new(&mut flat);
        let config = BackendConfig::from_lifted_region(&region)
            .with_alloc(kind)
            .with_memory_guard(&guard);
        let compiled = compile_function(&region.function, &config).unwrap();
        let runner = CompiledRunner::new(&compiled).unwrap();
        let mut state = CpuState::new();
        state.pc = CODE;
        state.x[1] = 0;
        // SAFETY: the state, base and guard outlive the call and are not otherwise borrowed.
        let exit = unsafe { runner.run_raw_guarded(&mut state, base) };
        assert!(!exit.is_data_abort(), "{}", kind.name());
        let bytes = state.z[0].to_bytes();
        for (lane, byte) in bytes.iter().take(16).enumerate() {
            assert_eq!(*byte, lane as u8 + 1, "{}", kind.name());
        }
    }
}

// ---------------------------------------------------------------------------
// Guards are opt-in and atomics are probed
// ---------------------------------------------------------------------------

#[test]
fn unguarded_compilation_is_unchanged_and_guarded_atomics_are_probed() {
    let function = scalar_load_function(8, false, Type::I64, 0x1000);
    let unguarded = compile_function(&function, &BackendConfig::default()).unwrap();
    assert!(!unguarded.guarded);
    assert!(unguarded.exits.iter().all(|exit| exit.recovery.is_none()));

    for kind in ALLOCATORS {
        // A mapped page: the exclusive load reads it.
        let atomic = exclusive_function();
        let mut memory = PagedMemory::new(&[Page::Mapped, Page::Unmapped]);
        memory.bytes[0x800..0x808].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
        let mut state = seed(0x800);
        let run = run_guarded(&atomic, kind, &mut state, &mut memory);
        assert!(!run.exit.is_data_abort(), "{}", kind.name());
        assert_eq!(state.x[1], 0x1122_3344_5566_7788, "{}", kind.name());

        // An unmapped page: a data abort at the instruction, nothing written back.
        let mut state = seed(0x1000);
        state.x[1] = 0xfeed;
        let run = run_guarded(&atomic, kind, &mut state, &mut memory);
        assert!(run.exit.is_data_abort(), "{}", kind.name());
        assert_eq!(run.site().pc, Some(0x1000), "{}", kind.name());
        assert_eq!(state.x[1], 0xfeed, "{}", kind.name());
    }
}

#[test]
fn plain_entry_points_refuse_to_misreport_a_guarded_fault() {
    let function = scalar_load_function(8, false, Type::I64, 0x1000);
    let mut memory = PagedMemory::new(&[Page::Mapped]);
    let base = memory.bytes.as_mut_ptr();
    let guard = MemoryGuard::new(&mut memory);
    let compiled = compile_guarded(&function, AllocKind::LinearScan, &guard);
    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = seed(0x1000);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: the state, base and guard outlive the call; the expected panic is caught here.
        unsafe { runner.run_raw(&mut state, base) };
    }));
    assert!(
        result.is_err(),
        "the plain entry point must not return a fake dispatch exit"
    );
}

// ---------------------------------------------------------------------------
// Pass pipeline and measured overhead
// ---------------------------------------------------------------------------

fn loop_words(limit: u32) -> Vec<u32> {
    let cmp = 0xF100_001F | ((limit & 0xfff) << 10);
    vec![
        movz(0, 0, 0, true),
        movz(1, 0x800, 0, true),
        ldst_unsigned(2, 1, 8, 0, true, false, true),
        addsub_imm(2, 2, 1, false, false, false, true),
        ldst_unsigned(2, 1, 8, 0, false, false, true),
        addsub_imm(0, 0, 1, false, false, false, true),
        cmp,
        b_cond(1, -20),
        exit_branch(),
    ]
}

fn loop_region() -> LiftedRegion {
    let words = loop_words(64);
    let mut memory = FlatMemory::new(0x10000);
    for (index, word) in words.iter().enumerate() {
        memory.write_u32(CODE + 4 * index as u64, *word).unwrap();
    }
    lift_region(&memory, CODE, Persona::BASELINE, RegionConfig::default()).unwrap()
}

#[test]
fn the_pass_pipeline_keeps_recovery_maps_executable() {
    let region = loop_region();
    let mut function = region.function.clone();
    let report = rox_t2::PassManager::new(1_000_000)
        .run(&mut function)
        .expect("pipeline");
    assert!(!report.is_empty());
    function.verify().expect("recovery maps survive the passes");
    for block in function.blocks() {
        for inst in block.insts() {
            if let Some(inst) = function.inst(*inst)
                && let InstKind::Load { mem, .. } | InstKind::Store { mem, .. } = inst.kind()
            {
                assert!(
                    function.recovery_map(mem.recovery).is_some(),
                    "every memory op keeps its recovery map"
                );
            }
        }
    }

    // A hand-built faulting load also survives the passes, and its guarded fault path fires.
    let mut faulting = scalar_load_function(8, false, Type::I64, 0x1000);
    rox_t2::PassManager::new(1_000_000)
        .run(&mut faulting)
        .expect("pipeline on the faulting load");
    faulting
        .verify()
        .expect("recovery map still dominates the load");
    let mut memory = PagedMemory::new(&[Page::Mapped, Page::Unmapped]);
    let base = memory.bytes.as_mut_ptr();
    let guard = MemoryGuard::new(&mut memory);
    let guarded = BackendConfig::default()
        .with_alloc(AllocKind::LinearScan)
        .with_memory_guard(&guard);
    let compiled = compile_function(&faulting, &guarded).expect("guarded compile");
    let runner = CompiledRunner::new(&compiled).unwrap();
    let mut state = CpuState::new();
    state.pc = 0x1000;
    state.x[0] = 0x1000; // the hole
    // SAFETY: the state, base and guard outlive the call and are not otherwise borrowed.
    let exit = unsafe { runner.run_raw_guarded(&mut state, base) };
    assert!(exit.is_data_abort(), "the optimised fault path still fires");
}

fn time_run(
    runner: &CompiledRunner,
    state: &mut CpuState,
    base: *mut u8,
    guarded: bool,
    rounds: u32,
) -> Duration {
    let start = Instant::now();
    for _ in 0..rounds {
        state.pc = CODE;
        state.x[0] = 0;
        state.x[1] = 0x800;
        if guarded {
            // SAFETY: the state, base and guard outlive every call and are not otherwise
            // borrowed while the runner executes.
            let exit = unsafe { runner.run_raw_guarded(state, base) };
            assert!(!exit.is_data_abort());
        } else {
            // SAFETY: as above, for the unguarded entry point.
            let exit = unsafe { runner.run_raw(state, base) };
            assert_eq!(exit.reason, ExitReason::Dispatch);
        }
    }
    start.elapsed()
}

#[test]
fn guarded_memory_overhead_is_measured() {
    let region = loop_region();
    let mut direct_memory = FlatMemory::new(0x10000);
    let mut guarded_memory = FlatMemory::new(0x10000);
    let direct_base = direct_memory.bytes.as_mut_ptr();
    let guarded_base = guarded_memory.bytes.as_mut_ptr();
    let guard = MemoryGuard::new(&mut guarded_memory);

    let direct_config =
        BackendConfig::from_lifted_region(&region).with_alloc(AllocKind::LinearScan);
    let guarded_config = BackendConfig::from_lifted_region(&region)
        .with_alloc(AllocKind::LinearScan)
        .with_memory_guard(&guard);
    let direct = compile_function(&region.function, &direct_config).unwrap();
    let guarded = compile_function(&region.function, &guarded_config).unwrap();
    assert!(
        guarded.code.len() > direct.code.len(),
        "guarded code adds probes"
    );

    let direct_runner = CompiledRunner::new(&direct).unwrap();
    let guarded_runner = CompiledRunner::new(&guarded).unwrap();
    let mut state = CpuState::new();
    let rounds = 500;

    // Warm both paths before timing.
    let direct_warm = time_run(&direct_runner, &mut state, direct_base, false, 20);
    let guarded_warm = time_run(&guarded_runner, &mut state, guarded_base, true, 20);
    let direct_time = time_run(&direct_runner, &mut state, direct_base, false, rounds);
    let guarded_time = time_run(&guarded_runner, &mut state, guarded_base, true, rounds);

    let per_round = |time: Duration| time.as_nanos() as f64 / f64::from(rounds);
    let direct_ns = per_round(direct_time);
    let guarded_ns = per_round(guarded_time);
    let ratio = guarded_ns / direct_ns.max(1.0);
    println!(
        "guarded memory overhead: direct {direct_ns:.0} ns/run, guarded {guarded_ns:.0} ns/run, \
         {ratio:.2}x; code {} -> {} bytes (warm {:.0}/{:.0} ns)",
        direct.code.len(),
        guarded.code.len(),
        per_round(direct_warm),
        per_round(guarded_warm)
    );
    // Two memory operations per iteration over 64 iterations: the probe path is a host call,
    // so it is materially slower, but it must never be catastrophically so.
    assert!(
        ratio < 100.0,
        "guarded path regressed unexpectedly: {ratio:.1}x"
    );

    // Both paths perform the same architectural work.
    assert_eq!(
        direct_memory.bytes[0x800..0x808],
        guarded_memory.bytes[0x800..0x808]
    );
}
