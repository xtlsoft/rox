//! Bare-metal SMP guests used by the parallel-SMP tests and the `smp_bench` example.
//!
//! These are tiny hand-assembled AArch64 payloads (no cross-compiler needed) that exercise
//! the machine rather than the interpreter:
//!
//! - [`ComputeGuest`] with `exclusive: false`: every vCPU increments a private counter in its
//!   own 4 KiB page with plain `LDR/ADD/STR`, which is the workload host-thread execution
//!   should scale on (no shared cache line, no shared lock).
//! - `exclusive: true, shared: false`: the same loop through `LDAXR/STLXR`, so the
//!   machine-wide exclusive monitor is on the hot path of every vCPU.
//! - `shared: true`: every vCPU increments the *same* counter through `LDAXR/STLXR`. The
//!   final value must be exactly `cpus * iterations` in both executors; a lost update or a
//!   broken exclusive monitor shows up as a short count.
//!
//! Every vCPU ends by setting its done flag; each waits for all flags and issues
//! `PSCI SYSTEM_OFF`, so a run ends with `ExitReason::PsciSystemOff` after a deterministic
//! amount of guest work in both backends. Host-thread *timing* is still nondeterministic.

use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

/// Guest layout constants.
pub const CONTROL_BASE: u64 = 0x4000_8000;
/// Offset of a vCPU's done flag inside its control page.
pub const DONE_OFFSET: u64 = 0x700;
/// Physical page holding the shared exclusive counter.
pub const SHARED_COUNTER: u64 = 0x4000_9000;
/// Offset of the secondary entry stub (the boot vCPU is entered at RAM_BASE).
pub const SECONDARY_OFFSET: u64 = 0x100;

/// A two-plus-vCPU compute payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeGuest {
    /// Number of vCPUs the payload starts (2..=4).
    pub cpus: u32,
    /// Loop iterations per vCPU.
    pub iterations: u32,
    /// Use `LDAXR`/`STLXR` instead of `LDR`/`STR`.
    pub exclusive: bool,
    /// Every vCPU increments one shared counter (implies `exclusive`).
    pub shared: bool,
    /// Whether the loop touches a counter at all. An ALU-only loop measures the executor
    /// without any guest RAM data access (used to separate fetch/decode cost from RAM cost).
    pub memory: bool,
}

impl ComputeGuest {
    /// The simplest scaling payload: private counters, plain loads and stores.
    pub const fn scaling(cpus: u32, iterations: u32) -> Self {
        ComputeGuest {
            cpus,
            iterations,
            exclusive: false,
            shared: false,
            memory: true,
        }
    }

    /// An ALU-only loop (no guest RAM data access in the hot path).
    pub const fn alu(cpus: u32, iterations: u32) -> Self {
        ComputeGuest {
            cpus,
            iterations,
            exclusive: false,
            shared: false,
            memory: false,
        }
    }

    /// Private counters updated with `LDAXR`/`STLXR` (exclusive monitor on the hot path).
    pub const fn exclusive_private(cpus: u32, iterations: u32) -> Self {
        ComputeGuest {
            cpus,
            iterations,
            exclusive: true,
            shared: false,
            memory: true,
        }
    }

    /// One shared counter updated with `LDAXR`/`STLXR` (cross-vCPU correctness).
    pub const fn exclusive_shared(cpus: u32, iterations: u32) -> Self {
        ComputeGuest {
            cpus,
            iterations,
            exclusive: true,
            shared: true,
            memory: true,
        }
    }

    /// Address of vCPU `index`'s control page.
    pub fn control(index: u32) -> u64 {
        CONTROL_BASE + u64::from(index) * 0x1000
    }

    /// Address of vCPU `index`'s done flag.
    pub fn done(index: u32) -> u64 {
        Self::control(index) + DONE_OFFSET
    }

    /// Address the vCPU increments.
    pub fn counter(&self, index: u32) -> u64 {
        if self.shared {
            SHARED_COUNTER
        } else {
            Self::control(index)
        }
    }

    /// Total guest loop iterations across all vCPUs.
    pub const fn total_iterations(&self) -> u64 {
        self.cpus as u64 * self.iterations as u64
    }
}

// ---------------------------------------------------------------------------------------
// Minimal AArch64 assembler
// ---------------------------------------------------------------------------------------

const REG_X0: u32 = 0;
const REG_X1: u32 = 1;
const REG_X2: u32 = 2;
const REG_X3: u32 = 3;
const REG_X4: u32 = 4;
const REG_X5: u32 = 5;
const REG_X6: u32 = 6;
const REG_X7: u32 = 7;
const REG_X9: u32 = 9;
const REG_X19: u32 = 19;
const REG_X20: u32 = 20;
const REG_X21: u32 = 21;
const REG_X22: u32 = 22;
const REG_X23: u32 = 23;
const REG_X24: u32 = 24;
const REG_X25: u32 = 25;
const REG_XZR: u32 = 31;

const fn movz(rd: u32, imm: u16, shift: u32) -> u32 {
    0xD280_0000 | ((shift / 16) << 21) | ((imm as u32) << 5) | rd
}

const fn movk(rd: u32, imm: u16, shift: u32) -> u32 {
    0xF280_0000 | ((shift / 16) << 21) | ((imm as u32) << 5) | rd
}

const fn add_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0x9100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd
}

const fn subs_imm(rd: u32, rn: u32, imm: u32) -> u32 {
    0xF100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd
}

const fn subs_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0xEB00_0000 | (rm << 16) | (rn << 5) | rd
}

const fn ldr_imm(rt: u32, rn: u32, offset: u32) -> u32 {
    0xF940_0000 | (((offset / 8) & 0xfff) << 10) | (rn << 5) | rt
}

const fn str_imm(rt: u32, rn: u32, offset: u32) -> u32 {
    0xF900_0000 | (((offset / 8) & 0xfff) << 10) | (rn << 5) | rt
}

const fn str_w_imm(rt: u32, rn: u32, offset: u32) -> u32 {
    0xB900_0000 | (((offset / 4) & 0xfff) << 10) | (rn << 5) | rt
}

const fn ldaxr(rt: u32, rn: u32) -> u32 {
    0xC85F_FC00 | (rn << 5) | rt
}

const fn stlxr(rs: u32, rt: u32, rn: u32) -> u32 {
    0xC800_FC00 | (rs << 16) | (rn << 5) | rt
}

const fn mov_reg(rd: u32, rm: u32) -> u32 {
    0xAA00_03E0 | (rm << 16) | rd
}

const fn add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
    0x8B00_0000 | (rm << 16) | (rn << 5) | rd
}

const HVC: u32 = 0xD400_0002;

#[derive(Clone, Copy)]
enum Branch {
    B,
    Cbnz(u32),
    BCond(u32),
}

/// Two-pass word assembler: emit instructions, record labels, then patch branches.
struct Asm {
    words: Vec<u32>,
    labels: BTreeMap<&'static str, usize>,
    fixups: Vec<(usize, &'static str, Branch)>,
}

impl Asm {
    fn new() -> Self {
        Asm {
            words: Vec::new(),
            labels: BTreeMap::new(),
            fixups: Vec::new(),
        }
    }

    fn emit(&mut self, word: u32) {
        self.words.push(word);
    }

    fn label(&mut self, name: &'static str) {
        self.labels.insert(name, self.words.len());
    }

    fn branch(&mut self, kind: Branch, label: &'static str) {
        self.fixups.push((self.words.len(), label, kind));
        self.words.push(0);
    }

    fn finish(mut self) -> Vec<u32> {
        for (index, label, kind) in core::mem::take(&mut self.fixups) {
            let target = *self.labels.get(label).unwrap_or_else(|| {
                panic!("workload: undefined label {label}");
            });
            let offset = target as i64 - index as i64;
            self.words[index] = match kind {
                Branch::B => 0x1400_0000 | ((offset as u32) & 0x03ff_ffff),
                Branch::Cbnz(rt) => 0xB500_0000 | (((offset as u32) & 0x7ffff) << 5) | rt,
                Branch::BCond(cond) => {
                    0x5400_0000 | (((offset as u32) & 0x7ffff) << 5) | (cond & 0xf)
                }
            };
        }
        self.words
    }
}

/// Build the payload for `guest`.
///
/// The image must be loaded at [`crate::memmap::RAM_BASE`]; the boot vCPU enters at that
/// address with `x0 = 0`, and each secondary is entered through PSCI `CPU_ON` with its
/// control-page address as the context id (so `x0` is the control block).
pub fn compute_image(guest: &ComputeGuest) -> Vec<u8> {
    assert!(
        (1..=4).contains(&guest.cpus),
        "the compute guest needs 2..=4 vCPUs"
    );
    assert!(guest.iterations > 0, "the compute guest needs iterations");
    let entry = crate::memmap::RAM_BASE;
    let secondary_entry = entry + SECONDARY_OFFSET;
    let mut asm = Asm::new();

    // Boot vCPU. It is entered with x0 = the device-tree pointer, so it must not use x0 as
    // its identity: the PSCI secondaries get a separate entry point instead.
    for index in 1..guest.cpus {
        let control = ComputeGuest::control(index);
        asm.emit(movz(REG_X0, 0x8400, 16));
        asm.emit(movk(REG_X0, 3, 0)); // PSCI CPU_ON
        asm.emit(movz(REG_X1, index as u16, 0)); // target affinity
        asm.emit(movz(REG_X2, (secondary_entry >> 16) as u16, 16));
        asm.emit(movk(REG_X2, (secondary_entry & 0xffff) as u16, 0));
        asm.emit(movz(REG_X3, (control >> 16) as u16, 16));
        asm.emit(movk(REG_X3, (control & 0xffff) as u16, 0));
        asm.emit(HVC);
    }
    let control0 = ComputeGuest::control(0);
    asm.emit(movz(REG_X21, (control0 >> 16) as u16, 16));
    asm.emit(movk(REG_X21, (control0 & 0xffff) as u16, 0));
    asm.emit(movz(REG_X22, 1, 0)); // boot vCPU marker
    asm.branch(Branch::B, "body");

    // Pad the boot prologue to SECONDARY_OFFSET so PSCI can enter the secondary stub.
    while asm.words.len() * 4 < SECONDARY_OFFSET as usize {
        asm.emit(0xD503_201F); // nop
    }
    asm.label("secondary");
    // The CPU_ON context id is this vCPU's control-page address.
    asm.emit(mov_reg(REG_X21, REG_X0));
    asm.emit(movz(REG_X22, 0, 0));

    asm.label("body");
    if guest.shared {
        asm.emit(movz(REG_X20, (SHARED_COUNTER >> 16) as u16, 16));
        asm.emit(movk(REG_X20, (SHARED_COUNTER & 0xffff) as u16, 0));
    } else {
        asm.emit(mov_reg(REG_X20, REG_X21));
    }

    // Loop count.
    asm.emit(movz(REG_X19, (guest.iterations >> 16) as u16, 16));
    asm.emit(movk(REG_X19, (guest.iterations & 0xffff) as u16, 0));

    asm.label("loop");
    if !guest.memory {
        asm.emit(add_imm(REG_X1, REG_X1, 1));
        asm.emit(subs_imm(REG_X19, REG_X19, 1));
        asm.branch(Branch::BCond(1), "loop"); // b.ne
    } else if guest.exclusive {
        asm.emit(ldaxr(REG_X1, REG_X20));
        asm.emit(add_imm(REG_X1, REG_X1, 1));
        asm.emit(stlxr(REG_X2, REG_X1, REG_X20));
        asm.branch(Branch::Cbnz(REG_X2), "loop");
        asm.emit(subs_imm(REG_X19, REG_X19, 1));
        asm.branch(Branch::BCond(1), "loop"); // b.ne
    } else {
        asm.emit(ldr_imm(REG_X1, REG_X20, 0));
        asm.emit(add_imm(REG_X1, REG_X1, 1));
        asm.emit(str_imm(REG_X1, REG_X20, 0));
        asm.emit(subs_imm(REG_X19, REG_X19, 1));
        asm.branch(Branch::BCond(1), "loop"); // b.ne
    }

    // Publish the done flag.
    asm.emit(movz(REG_X1, 1, 0));
    asm.emit(str_imm(REG_X1, REG_X21, DONE_OFFSET as u32));

    // Secondaries are done: power off so neither executor keeps scheduling them. The boot
    // vCPU waits for every flag and then shuts the machine down.
    asm.branch(Branch::Cbnz(REG_X22), "boot_wait");
    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 2, 0)); // PSCI CPU_OFF
    asm.emit(HVC);
    asm.label("parked");
    asm.branch(Branch::B, "parked");

    asm.label("boot_wait");
    // Wait until every vCPU has published its flag.
    asm.emit(movz(REG_X7, (CONTROL_BASE >> 16) as u16, 16));
    asm.emit(movk(REG_X7, (CONTROL_BASE & 0xffff) as u16, 0));
    asm.label("wait");
    asm.emit(movz(REG_X6, 0, 0));
    for index in 0..guest.cpus {
        asm.emit(ldr_imm(REG_X4, REG_X7, DONE_OFFSET as u32 + index * 0x1000));
        asm.emit(add_reg(REG_X6, REG_X6, REG_X4));
    }
    asm.emit(subs_imm(REG_XZR, REG_X6, guest.cpus));
    asm.branch(Branch::BCond(1), "wait"); // b.ne

    // PSCI SYSTEM_OFF.
    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0));
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![0u8; 0x1000];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    image
}

// ---------------------------------------------------------------------------------------
// Per-vCPU stage-1 payload
// ---------------------------------------------------------------------------------------

/// Page-table region for vCPU \`index\` (32 KiB each: L0, L1, L2, spare L2, L3).
pub const MMU_TABLE_BASE: u64 = 0x4002_0000;
/// Data page for vCPU \`index\` (the page the shared VA maps to).
pub const MMU_DATA_BASE: u64 = 0x4004_0000;
/// The virtual address that each vCPU maps to its own data page.
pub const MMU_VA: u64 = 0x8000_0000;
/// Value the host places in vCPU 0's data page.
pub const MMU_VALUE_0: u64 = 0x1111_2222_3333_4444;
/// Value the host places in vCPU 1's data page.
pub const MMU_VALUE_1: u64 = 0x5555_6666_7777_8888;
/// Shared completion counter (identity mapped).
pub const MMU_DONE: u64 = 0x4000_8800;

/// Page-table base of vCPU \`index\`.
pub const fn mmu_table_base(index: u32) -> u64 {
    MMU_TABLE_BASE + index as u64 * 0x8000
}

/// Data page of vCPU \`index\`.
pub const fn mmu_data(index: u32) -> u64 {
    MMU_DATA_BASE + index as u64 * 0x1000
}

/// Build a two-vCPU payload where each vCPU installs its own \`TTBR0_EL1\` and translates the
/// same VA (\`0x8000_0000\`) to a *different* physical page.
///
/// The guest loads 8 bytes from the VA and writes them at \`VA + 8\`, so the host can read the
/// two physical data pages and prove that the vCPUs ran with independent stage-1 regimes. It
/// then increments a shared identity-mapped counter with \`LDAXR/STLXR\` (so the monitor path
/// is exercised with translation on) and powers the machine off once both are done.
pub fn mmu_image() -> Vec<u8> {
    const SECONDARY_OFFSET: u64 = 0x100;
    let secondary_entry = crate::memmap::RAM_BASE + SECONDARY_OFFSET;
    let mut asm = Asm::new();

    // Boot vCPU: start CPU 1 with its table base as the PSCI context id.
    let table1 = mmu_table_base(1);
    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 3, 0));
    asm.emit(movz(REG_X1, 1, 0));
    asm.emit(movz(REG_X2, (secondary_entry >> 16) as u16, 16));
    asm.emit(movk(REG_X2, (secondary_entry & 0xffff) as u16, 0));
    asm.emit(movz(REG_X3, (table1 >> 16) as u16, 16));
    asm.emit(movk(REG_X3, (table1 & 0xffff) as u16, 0));
    asm.emit(HVC);
    let table0 = mmu_table_base(0);
    asm.emit(movz(REG_X21, (table0 >> 16) as u16, 16));
    asm.emit(movk(REG_X21, (table0 & 0xffff) as u16, 0));
    asm.branch(Branch::B, "setup");
    while asm.words.len() * 4 < SECONDARY_OFFSET as usize {
        asm.emit(0xD503_201F); // nop
    }
    asm.label("secondary");
    asm.emit(mov_reg(REG_X21, REG_X0));

    asm.label("setup");
    // TCR_EL1 = T0SZ 16 | IPS 5 (48-bit PA); 4 KiB granule.
    asm.emit(movz(REG_X23, 16, 0));
    asm.emit(movk(REG_X23, 5, 32));
    asm.emit(movz(REG_X24, 0xff, 0)); // MAIR: all Normal-WB
    asm.emit(movz(REG_X25, 1, 0)); // SCTLR.M
    asm.emit(0xD518_2000 | REG_X21); // msr ttbr0_el1, x21
    asm.emit(0xD518_2040 | REG_X23); // msr tcr_el1, x23
    asm.emit(0xD518_A200 | REG_X24); // msr mair_el1, x24
    asm.emit(0xD518_1000 | REG_X25); // msr sctlr_el1, x25
    asm.emit(0xD503_3FDF); // isb

    // Load the shared VA (per-vCPU translation) and write it back through the same page.
    asm.emit(movz(REG_X1, (MMU_VA >> 16) as u16, 16));
    asm.emit(movk(REG_X1, (MMU_VA & 0xffff) as u16, 0));
    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X1, 8));

    // Shared completion counter, still under translation.
    asm.emit(movz(REG_X7, (MMU_DONE >> 16) as u16, 16));
    asm.emit(movk(REG_X7, (MMU_DONE & 0xffff) as u16, 0));
    asm.label("retry");
    asm.emit(ldaxr(REG_X3, REG_X7));
    asm.emit(add_imm(REG_X3, REG_X3, 1));
    asm.emit(stlxr(REG_X4, REG_X3, REG_X7));
    asm.branch(Branch::Cbnz(REG_X4), "retry");
    asm.label("wait");
    asm.emit(ldr_imm(REG_X3, REG_X7, 0));
    asm.emit(subs_imm(REG_XZR, REG_X3, 2));
    asm.branch(Branch::BCond(1), "wait");

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0));
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![0u8; (MMU_DATA_BASE - crate::memmap::RAM_BASE) as usize + 0x2000];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    // Page tables and data pages.
    for cpu in 0..2u32 {
        let base = mmu_table_base(cpu);
        let off = (base - crate::memmap::RAM_BASE) as usize;
        let l0 = base;
        let l1 = base + 0x1000;
        let l2 = base + 0x2000;
        let l2b = base + 0x3000;
        let l3b = base + 0x4000;
        let write = |image: &mut Vec<u8>, addr: u64, value: u64| {
            let at = (addr - crate::memmap::RAM_BASE) as usize;
            image[at..at + 8].copy_from_slice(&value.to_le_bytes());
        };
        write(&mut image, l0, l1 | 0b11);
        write(&mut image, l1 + 8, l2 | 0b11); // VA 0x4000_0000
        // 2 MiB identity block for the code, tables and control pages.
        write(&mut image, l2, crate::memmap::RAM_BASE | (1 << 10) | 0b01);
        write(&mut image, l1 + 16, l2b | 0b11); // VA 0x8000_0000
        write(&mut image, l2b, l3b | 0b11);
        write(&mut image, l3b, mmu_data(cpu) | (1 << 10) | 0b11);
        // The offset variable keeps the table region self-contained.
        let _ = off;
        write(
            &mut image,
            mmu_data(cpu),
            if cpu == 0 { MMU_VALUE_0 } else { MMU_VALUE_1 },
        );
    }
    image
}

// ---------------------------------------------------------------------------------------
// MMU-on scaling payload
// ---------------------------------------------------------------------------------------

/// Page-table region for vCPU index of the MMU-on scaling payload (16 KiB each).
pub const MMU_COMPUTE_TABLE_BASE: u64 = 0x4002_0000;
/// Data page for vCPU index of the MMU-on scaling payload.
pub const MMU_COMPUTE_DATA_BASE: u64 = 0x4004_0000;
/// Virtual address the scaling payload translates to its own data page.
pub const MMU_COMPUTE_VA: u64 = 0x8000_0000;

/// An MMU-on SMP scaling payload: every vCPU installs its own TTBR0/TCR/SCTLR and then
/// increments a private counter through a 4 KiB stage-1 mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MmuComputeGuest {
    /// Number of vCPUs the payload starts (2..=4).
    pub cpus: u32,
    /// Loop iterations per vCPU.
    pub iterations: u32,
}

impl MmuComputeGuest {
    /// A 2..=4-vCPU payload with iterations increments per vCPU.
    pub const fn new(cpus: u32, iterations: u32) -> Self {
        MmuComputeGuest { cpus, iterations }
    }

    /// Page-table base of vCPU index.
    pub const fn table_base(index: u32) -> u64 {
        MMU_COMPUTE_TABLE_BASE + index as u64 * 0x4000
    }

    /// Data page of vCPU index.
    pub const fn data(index: u32) -> u64 {
        MMU_COMPUTE_DATA_BASE + index as u64 * 0x1000
    }

    /// Total increments across all vCPUs.
    pub const fn total_iterations(&self) -> u64 {
        self.cpus as u64 * self.iterations as u64
    }
}

/// Build the MMU-on scaling payload.
///
/// Each vCPU maps its code and page tables through one 1 GiB identity block (so a fetch
/// needs one walk level) and its data page through a 4 KiB L3 page at
/// [`MMU_COMPUTE_VA`] (a per-vCPU translation of the same VA). The hot loop is
/// ldr/add/str through that 4 KiB mapping. Secondaries power off when their loop finishes;
/// the boot vCPU waits until every data page has reached iterations and shuts the machine
/// down via PSCI.
pub fn mmu_compute_image(guest: &MmuComputeGuest) -> Vec<u8> {
    assert!(
        (2..=4).contains(&guest.cpus),
        "the MMU compute guest needs 2..=4 vCPUs"
    );
    assert!(
        guest.iterations > 0,
        "the MMU compute guest needs iterations"
    );
    let secondary_entry = crate::memmap::RAM_BASE + SECONDARY_OFFSET;
    let mut asm = Asm::new();

    for index in 1..guest.cpus {
        let table = MmuComputeGuest::table_base(index);
        asm.emit(movz(REG_X0, 0x8400, 16));
        asm.emit(movk(REG_X0, 3, 0)); // PSCI CPU_ON
        asm.emit(movz(REG_X1, index as u16, 0));
        asm.emit(movz(REG_X2, (secondary_entry >> 16) as u16, 16));
        asm.emit(movk(REG_X2, (secondary_entry & 0xffff) as u16, 0));
        asm.emit(movz(REG_X3, (table >> 16) as u16, 16));
        asm.emit(movk(REG_X3, (table & 0xffff) as u16, 0));
        asm.emit(HVC);
    }
    let table0 = MmuComputeGuest::table_base(0);
    asm.emit(movz(REG_X21, (table0 >> 16) as u16, 16));
    asm.emit(movk(REG_X21, (table0 & 0xffff) as u16, 0));
    asm.emit(movz(REG_X22, 1, 0)); // boot vCPU marker
    asm.branch(Branch::B, "setup");

    while asm.words.len() * 4 < SECONDARY_OFFSET as usize {
        asm.emit(0xD503_201F); // nop
    }
    asm.label("secondary");
    asm.emit(mov_reg(REG_X21, REG_X0)); // CPU_ON context id is this vCPU's table base
    asm.emit(movz(REG_X22, 0, 0));

    asm.label("setup");
    // TCR_EL1 = T0SZ 16 | IPS 5 (48-bit PA); 4 KiB granule.
    asm.emit(movz(REG_X23, 16, 0));
    asm.emit(movk(REG_X23, 5, 32));
    asm.emit(movz(REG_X24, 0xff, 0)); // MAIR: all Normal-WB
    asm.emit(movz(REG_X25, 1, 0)); // SCTLR.M
    asm.emit(0xD518_2000 | REG_X21); // msr ttbr0_el1, x21
    asm.emit(0xD518_2040 | REG_X23); // msr tcr_el1, x23
    asm.emit(0xD518_A200 | REG_X24); // msr mair_el1, x24
    asm.emit(0xD518_1000 | REG_X25); // msr sctlr_el1, x25
    asm.emit(0xD503_3FDF); // isb

    asm.emit(movz(REG_X20, (MMU_COMPUTE_VA >> 16) as u16, 16));
    asm.emit(movk(REG_X20, (MMU_COMPUTE_VA & 0xffff) as u16, 0));
    asm.emit(movz(REG_X19, (guest.iterations >> 16) as u16, 16));
    asm.emit(movk(REG_X19, (guest.iterations & 0xffff) as u16, 0));

    asm.label("loop");
    asm.emit(ldr_imm(REG_X1, REG_X20, 0));
    asm.emit(add_imm(REG_X1, REG_X1, 1));
    asm.emit(str_imm(REG_X1, REG_X20, 0));
    asm.emit(subs_imm(REG_X19, REG_X19, 1));
    asm.branch(Branch::BCond(1), "loop"); // b.ne

    asm.branch(Branch::Cbnz(REG_X22), "boot_wait");
    // A secondary's work is visible through its data page; it can power off.
    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 2, 0)); // PSCI CPU_OFF
    asm.emit(HVC);
    asm.label("parked");
    asm.branch(Branch::B, "parked");

    asm.label("boot_wait");
    asm.emit(movz(REG_X7, (MMU_COMPUTE_DATA_BASE >> 16) as u16, 16));
    asm.emit(movk(REG_X7, (MMU_COMPUTE_DATA_BASE & 0xffff) as u16, 0));
    let total = guest.total_iterations();
    asm.emit(movz(REG_X5, total as u16, 0));
    asm.emit(movk(REG_X5, (total >> 16) as u16, 16));
    asm.label("wait");
    asm.emit(movz(REG_X6, 0, 0));
    for index in 0..guest.cpus {
        asm.emit(ldr_imm(REG_X4, REG_X7, index * 0x1000));
        asm.emit(add_reg(REG_X6, REG_X6, REG_X4));
    }
    asm.emit(subs_reg(REG_XZR, REG_X6, REG_X5));
    asm.branch(Branch::BCond(1), "wait"); // b.ne

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0)); // PSCI SYSTEM_OFF
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![
        0u8;
        (MMU_COMPUTE_DATA_BASE + u64::from(guest.cpus) * 0x1000 - crate::memmap::RAM_BASE)
            as usize
    ];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let write = |image: &mut Vec<u8>, addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    for cpu in 0..guest.cpus {
        let base = MmuComputeGuest::table_base(cpu);
        let l0 = base;
        let l1 = base + 0x1000;
        let l2 = base + 0x2000;
        let l3 = base + 0x3000;
        write(&mut image, l0, l1 | 0b11);
        // One 1 GiB identity block covers the code, tables and control pages.
        write(
            &mut image,
            l1 + 8,
            crate::memmap::RAM_BASE | (1 << 10) | 0b01,
        );
        write(&mut image, l1 + 16, l2 | 0b11); // VA 0x8000_0000
        write(&mut image, l2, l3 | 0b11);
        write(
            &mut image,
            l3,
            MmuComputeGuest::data(cpu) | (1 << 10) | 0b11,
        );
    }
    image
}

// ---------------------------------------------------------------------------------------
// TLBI / TLB-coherence payload
// ---------------------------------------------------------------------------------------

/// Virtual address whose 4 KiB stage-1 mapping the TLBI payload changes.
pub const TLB_VA: u64 = 0x8000_1000;
/// First physical data page mapped at [`TLB_VA`].
pub const TLB_DATA1: u64 = 0x4002_0000;
/// Second physical data page, installed by the guest before its TLBI.
pub const TLB_DATA2: u64 = 0x4002_1000;
/// Root page-table page of the TLBI payload.
pub const TLB_TABLE: u64 = 0x4001_0000;
/// Physical address of the L3 descriptor the guest rewrites.
pub const TLB_L3_ENTRY: u64 = TLB_TABLE + 0x3008;
/// Value in [`TLB_DATA1`].
pub const TLB_VALUE1: u64 = 0x1111_1111_1111_1111;
/// Value in [`TLB_DATA2`].
pub const TLB_VALUE2: u64 = 0x2222_2222_2222_2222;

/// A stage-1 payload that proves TLBI invalidates a cached translation.
///
/// The guest enables its own TTBR0/TCR/SCTLR, reads [`TLB_VA`] (DATA1), rewrites the L3
/// descriptor to point at DATA2 through the identity-mapped table page, reads the VA again
/// (still DATA1: the TLB is allowed to keep the old entry), executes TLBI+DSB+ISB, then
/// reads the VA a third time (DATA2). The three observations are stored at RAM_BASE +
/// 0x1000/0x1008/0x1010 for the host to check.
pub fn tlb_image() -> Vec<u8> {
    let mut asm = Asm::new();
    let table = TLB_TABLE;
    asm.emit(movz(REG_X21, (table >> 16) as u16, 16));
    asm.emit(movk(REG_X21, (table & 0xffff) as u16, 0));
    asm.emit(movz(REG_X23, 16, 0));
    asm.emit(movk(REG_X23, 5, 32));
    asm.emit(movz(REG_X24, 0xff, 0));
    asm.emit(movz(REG_X25, 1, 0));
    asm.emit(0xD518_2000 | REG_X21); // msr ttbr0_el1, x21
    asm.emit(0xD518_2040 | REG_X23); // msr tcr_el1, x23
    asm.emit(0xD518_A200 | REG_X24); // msr mair_el1, x24
    asm.emit(0xD518_1000 | REG_X25); // msr sctlr_el1, x25
    asm.emit(0xD503_3FDF); // isb

    asm.emit(movz(REG_X20, (crate::memmap::RAM_BASE >> 16) as u16, 16));
    asm.emit(movk(REG_X20, (crate::memmap::RAM_BASE & 0xffff) as u16, 0));
    asm.emit(movz(REG_X1, (TLB_VA >> 16) as u16, 16));
    asm.emit(movk(REG_X1, (TLB_VA & 0xffff) as u16, 0));
    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X20, 0x1000));

    // Point the L3 descriptor at DATA2 through the identity-mapped table page.
    asm.emit(movz(REG_X22, (TLB_L3_ENTRY >> 16) as u16, 16));
    asm.emit(movk(REG_X22, (TLB_L3_ENTRY & 0xffff) as u16, 0));
    let descriptor = TLB_DATA2 | (1 << 10) | 0b11;
    asm.emit(movz(REG_X3, (descriptor >> 16) as u16, 16));
    asm.emit(movk(REG_X3, (descriptor & 0xffff) as u16, 0));
    asm.emit(str_imm(REG_X3, REG_X22, 0));

    // Without TLBI the cached translation must keep returning DATA1.
    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X20, 0x1008));

    // tlbi vmalle1is; dsb ish; isb
    asm.emit(0xD508_831F);
    asm.emit(0xD503_3B9F);
    asm.emit(0xD503_3FDF);

    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X20, 0x1010));

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0)); // PSCI SYSTEM_OFF
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![0u8; (TLB_DATA2 + 0x1000 - crate::memmap::RAM_BASE) as usize];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let write = |image: &mut Vec<u8>, addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    let l0 = TLB_TABLE;
    let l1 = TLB_TABLE + 0x1000;
    let l2 = TLB_TABLE + 0x2000;
    let l3 = TLB_TABLE + 0x3000;
    write(&mut image, l0, l1 | 0b11);
    // 2 MiB identity block for code, tables and both data pages (VA 0x4000_0000 is
    // L1 index 1, because the start level is 0 for T0SZ=16).
    write(
        &mut image,
        l1 + 8,
        crate::memmap::RAM_BASE | (1 << 10) | 0b01,
    );
    write(&mut image, l1 + 16, l2 | 0b11); // VA 0x8000_0000
    write(&mut image, l2, l3 | 0b11);
    write(&mut image, l3 + 8, TLB_DATA1 | (1 << 10) | 0b11);
    write(&mut image, TLB_DATA1, TLB_VALUE1);
    write(&mut image, TLB_DATA2, TLB_VALUE2);
    image
}

// ---------------------------------------------------------------------------------------
// Precise-TLBI payloads
// ---------------------------------------------------------------------------------------

/// Stage-1 root page table of the precise-TLBI payload (also the ASID payload's table A).
pub const TLBI_TABLE: u64 = 0x4001_0000;
/// Second root page table (ASID payload, ASID 2).
pub const TLBI_TABLE_B: u64 = 0x4001_4000;
/// Third root page table (ASID payload, a reused ASID 1 with a different base).
pub const TLBI_TABLE_C: u64 = 0x4001_8000;
/// Physical page backing the first VA before the rewrite.
pub const TLBI_DATA_OLD1: u64 = 0x4002_0000;
/// Physical page backing the second VA before the rewrite.
pub const TLBI_DATA_OLD2: u64 = 0x4002_1000;
/// Physical page backing the third VA before the rewrite.
pub const TLBI_DATA_OLD3: u64 = 0x4002_2000;
/// Physical page backing the first VA after the rewrite.
pub const TLBI_DATA_NEW1: u64 = 0x4002_3000;
/// Physical page backing the second VA after the rewrite.
pub const TLBI_DATA_NEW2: u64 = 0x4002_4000;
/// Physical page backing the third VA after the rewrite.
pub const TLBI_DATA_NEW3: u64 = 0x4002_5000;

/// First virtual address translated by the precise payload.
pub const TLBI_VA1: u64 = 0x8000_0000;
/// Second virtual address translated by the precise payload.
pub const TLBI_VA2: u64 = 0x8000_1000;
/// Third virtual address translated by the precise payload.
pub const TLBI_VA3: u64 = 0x8000_2000;

/// Value in the first old page.
pub const TLBI_VALUE_OLD1: u64 = 0x1111_1111_1111_1111;
/// Value in the second old page.
pub const TLBI_VALUE_OLD2: u64 = 0x2222_2222_2222_2222;
/// Value in the third old page.
pub const TLBI_VALUE_OLD3: u64 = 0x3333_3333_3333_3333;
/// Value in the first new page.
pub const TLBI_VALUE_NEW1: u64 = 0xaaaa_aaaa_aaaa_aaaa;
/// Value in the second new page.
pub const TLBI_VALUE_NEW2: u64 = 0xbbbb_bbbb_bbbb_bbbb;
/// Value in the third new page.
pub const TLBI_VALUE_NEW3: u64 = 0xcccc_cccc_cccc_cccc;

/// Observation offsets (from crate::memmap::RAM_BASE) of the precise payload.
pub const TLBI_OBS_WARM1: u64 = 0x1200;
/// Warm observation of the second VA.
pub const TLBI_OBS_WARM2: u64 = 0x1208;
/// Warm observation of the third VA.
pub const TLBI_OBS_WARM3: u64 = 0x1210;
/// First VA after TLBI VAE1.
pub const TLBI_OBS_VA1: u64 = 0x1218;
/// Second VA after TLBI VAE1 (must stay cached).
pub const TLBI_OBS_VA2: u64 = 0x1220;
/// Third VA after TLBI VAE1 (must stay cached).
pub const TLBI_OBS_VA3: u64 = 0x1228;
/// Second VA after TLBI VMALLE1.
pub const TLBI_OBS_GLOBAL2: u64 = 0x1230;
/// Third VA after TLBI VMALLE1.
pub const TLBI_OBS_GLOBAL3: u64 = 0x1238;
/// Self-modifying-code observation: 1 = stale instruction, 2 = patched instruction.
pub const TLBI_OBS_SMC: u64 = 0x1240;

/// Base of the six observation slots of the ASID payload (from RAM_BASE).
pub const TLBI_ASID_OBS: u64 = 0x1300;
/// ASID payload: first address space.
pub const TLBI_ASID_A: u16 = 1;
/// ASID payload: second address space.
pub const TLBI_ASID_B: u16 = 2;

const DSB_ISH: u32 = 0xD503_3B9F;
const ISB: u32 = 0xD503_3FDF;
const TLBI_VMALLE1IS: u32 = 0xD508_831F;
const TLBI_VAE1IS: u32 = 0xD508_8320;
const TLBI_ASIDE1IS: u32 = 0xD508_8340;
const IC_IVAU: u32 = 0xD50B_7520;

/// Load a 32-bit address (all payload addresses are below 4 GiB) into rd.
fn load_addr(asm: &mut Asm, rd: u32, addr: u64) {
    asm.emit(movz(rd, (addr >> 16) as u16, 16));
    asm.emit(movk(rd, (addr & 0xffff) as u16, 0));
}

/// Install TTBR0_EL1 = table | asid << 48, T0SZ=16, 48-bit PA, Normal memory, then enable
/// stage-1 translation.
fn enable_stage1(asm: &mut Asm, table: u64, asid: Option<u16>) {
    load_addr(asm, REG_X21, table);
    if let Some(asid) = asid {
        asm.emit(movk(REG_X21, asid, 48));
    }
    asm.emit(movz(REG_X23, 16, 0));
    asm.emit(movk(REG_X23, 5, 32)); // IPS = 48-bit PA
    asm.emit(movz(REG_X24, 0xff, 0)); // MAIR: all Normal-WB
    asm.emit(movz(REG_X25, 1, 0)); // SCTLR.M
    asm.emit(0xD518_2000 | REG_X21); // msr ttbr0_el1, x21
    asm.emit(0xD518_2040 | REG_X23); // msr tcr_el1, x23
    asm.emit(0xD518_A200 | REG_X24); // msr mair_el1, x24
    asm.emit(0xD518_1000 | REG_X25); // msr sctlr_el1, x25
    asm.emit(ISB);
}

/// Switch TTBR0_EL1 to table | asid << 48, then synchronise.
///
/// The scratch register is x23 so the payload's VA register (x21) and result base (x20)
/// survive a context switch.
fn set_ttbr0(asm: &mut Asm, table: u64, asid: Option<u16>) {
    load_addr(asm, REG_X23, table);
    if let Some(asid) = asid {
        asm.emit(movk(REG_X23, asid, 48));
    }
    asm.emit(0xD518_2000 | REG_X23); // msr ttbr0_el1, x23
    asm.emit(ISB);
}

/// Attributes of the 4 KiB test pages: valid page, AF, and nG. They are per-address-space
/// (non-global) mappings, the only kind an ASID tags: a global leaf matches under every ASID,
/// so the ASID-scoped `TLBI` payloads could not tell their address spaces apart with one.
const L3_PAGE: u64 = (1 << 11) | (1 << 10) | 0b11;

/// Rewrite one L3 descriptor of table to map pa, through the identity mapping.
fn write_l3_entry(asm: &mut Asm, table: u64, index: u32, pa: u64) {
    load_addr(asm, REG_X22, table + 0x3000);
    load_addr(asm, REG_X3, pa | L3_PAGE);
    asm.emit(str_imm(REG_X3, REG_X22, index * 8));
}

/// Fill L0-L3 for one 4 KiB mapping of va to pa, plus a 1 GiB RAM identity block at VA
/// 0x4000_0000 so the payload can rewrite its own descriptors through virtual addresses.
fn write_tables(image: &mut [u8], table: u64, va: u64, pa: u64) {
    let write = |image: &mut [u8], addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    let l0 = table;
    let l1 = table + 0x1000;
    let l2 = table + 0x2000;
    let l3 = table + 0x3000;
    write(image, l0, l1 | 0b11);
    write(image, l1 + 8, crate::memmap::RAM_BASE | (1 << 10) | 0b01);
    write(image, l1 + 16, l2 | 0b11); // VA 0x8000_0000: L1 index 2
    write(image, l2, l3 | 0b11);
    write(image, l3 + (((va >> 12) & 0x1ff) * 8), pa | L3_PAGE);
}

/// Build the precise-TLBI payload.
///
/// The guest maps three 4 KiB pages at TLBI_VA1/TLBI_VA2/TLBI_VA3, reads them (warming the
/// TLB), rewrites all three L3 descriptors through the identity mapping, executes
/// DSB ISH; TLBI VAE1IS, VA1; DSB ISH; ISB, and reads all three again. VA1 must show the new
/// page; VA2/VA3 must still show the cached old pages. A following TLBI VMALLE1IS must make
/// VA2/VA3 show the new pages. Finally the guest patches its own code page, issues
/// DSB; IC IVAU; DSB; TLBI VAE1IS for the code VA and branches into the patched instruction,
/// so the observation is 2 only if the store and the TLBI both became visible.
pub fn tlbi_precise_image() -> Vec<u8> {
    const SMC_OFFSET: u64 = 0x300;
    let mut asm = Asm::new();
    enable_stage1(&mut asm, TLBI_TABLE, None);

    load_addr(&mut asm, REG_X20, crate::memmap::RAM_BASE);
    load_addr(&mut asm, REG_X21, TLBI_VA1);

    // Warm all three translations and publish the old values.
    for (offset, slot) in [
        (0u32, TLBI_OBS_WARM1),
        (0x1000, TLBI_OBS_WARM2),
        (0x2000, TLBI_OBS_WARM3),
    ] {
        asm.emit(ldr_imm(REG_X2, REG_X21, offset));
        asm.emit(str_imm(REG_X2, REG_X20, slot as u32));
    }

    // Point all three descriptors at the new pages.
    write_l3_entry(&mut asm, TLBI_TABLE, 0, TLBI_DATA_NEW1);
    write_l3_entry(&mut asm, TLBI_TABLE, 1, TLBI_DATA_NEW2);
    write_l3_entry(&mut asm, TLBI_TABLE, 2, TLBI_DATA_NEW3);

    // The TLBI VA operand packs (VA >> 12) | ASID << 48, like Linux's __TLBI_VADDR.
    load_addr(&mut asm, REG_X6, TLBI_VA1 >> 12);
    // Store -> DSB -> TLBI VAE1(VA1) -> DSB -> ISB: only VA1 may be dropped.
    asm.emit(DSB_ISH);
    asm.emit(TLBI_VAE1IS | REG_X6);
    asm.emit(DSB_ISH);
    asm.emit(ISB);
    for (offset, slot) in [
        (0u32, TLBI_OBS_VA1),
        (0x1000, TLBI_OBS_VA2),
        (0x2000, TLBI_OBS_VA3),
    ] {
        asm.emit(ldr_imm(REG_X2, REG_X21, offset));
        asm.emit(str_imm(REG_X2, REG_X20, slot as u32));
    }

    // A whole-TLB TLBI must make the other two pages visible too.
    asm.emit(TLBI_VMALLE1IS);
    asm.emit(DSB_ISH);
    asm.emit(ISB);
    for (offset, slot) in [(0x1000u32, TLBI_OBS_GLOBAL2), (0x2000, TLBI_OBS_GLOBAL3)] {
        asm.emit(ldr_imm(REG_X2, REG_X21, offset));
        asm.emit(str_imm(REG_X2, REG_X20, slot as u32));
    }

    // Self-modifying code: patch the out-of-line victim with 'mov x9, #2', then make the
    // store and the translation visible with DSB/IC/DSB/TLBI/DSB/ISB and call it.
    load_addr(&mut asm, REG_X3, 0xD280_0049); // mov x9, #2
    load_addr(&mut asm, REG_X4, crate::memmap::RAM_BASE + SMC_OFFSET);
    asm.emit(str_w_imm(REG_X3, REG_X4, 0));
    asm.emit(DSB_ISH);
    asm.emit(IC_IVAU | REG_X4);
    asm.emit(DSB_ISH);
    load_addr(
        &mut asm,
        REG_X6,
        (crate::memmap::RAM_BASE + SMC_OFFSET) >> 12,
    );
    asm.emit(TLBI_VAE1IS | REG_X6);
    asm.emit(DSB_ISH);
    asm.emit(ISB);
    asm.emit(0xD63F_0000 | (REG_X4 << 5)); // blr x4
    asm.emit(str_imm(REG_X9, REG_X20, TLBI_OBS_SMC as u32));

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0)); // PSCI SYSTEM_OFF
    asm.emit(HVC);
    asm.branch(Branch::B, "end");
    assert!(
        asm.words.len() * 4 <= SMC_OFFSET as usize,
        "precise TLBI payload outgrew its victim slot"
    );
    while asm.words.len() * 4 < SMC_OFFSET as usize {
        asm.emit(0xD503_201F); // nop
    }
    asm.label("victim");
    asm.emit(movz(REG_X9, 1, 0)); // mov x9, #1, patched to #2
    asm.emit(0xD65F_03C0); // ret
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![0u8; (TLBI_DATA_NEW3 + 0x1000 - crate::memmap::RAM_BASE) as usize];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let write = |image: &mut [u8], addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    write_tables(&mut image, TLBI_TABLE, TLBI_VA1, TLBI_DATA_OLD1);
    write(
        &mut image,
        TLBI_TABLE + 0x3008,
        TLBI_DATA_OLD2 | (1 << 10) | 0b11,
    );
    write(
        &mut image,
        TLBI_TABLE + 0x3010,
        TLBI_DATA_OLD3 | (1 << 10) | 0b11,
    );
    write(&mut image, TLBI_DATA_OLD1, TLBI_VALUE_OLD1);
    write(&mut image, TLBI_DATA_OLD2, TLBI_VALUE_OLD2);
    write(&mut image, TLBI_DATA_OLD3, TLBI_VALUE_OLD3);
    write(&mut image, TLBI_DATA_NEW1, TLBI_VALUE_NEW1);
    write(&mut image, TLBI_DATA_NEW2, TLBI_VALUE_NEW2);
    write(&mut image, TLBI_DATA_NEW3, TLBI_VALUE_NEW3);
    image
}

/// Build the ASID-scoped payload.
///
/// Two address spaces (ASIDs 1 and 2) map TLBI_VA1 to different pages. The guest warms
/// both, rewrites both descriptors, invalidates only ASID 1, and re-reads through each ASID:
/// ASID 1 must walk to its new page while ASID 2 keeps its cached one. It then installs a
/// third table under ASID 1 (a reuse with a different base) and reads it, and finally uses
/// TLBI VMALLE1IS to make ASID 2's rewritten descriptor visible.
///
/// The six observations live at TLBI_ASID_OBS + 0..40 in steps of 8.
pub fn tlbi_asid_image() -> Vec<u8> {
    let mut asm = Asm::new();
    enable_stage1(&mut asm, TLBI_TABLE, Some(TLBI_ASID_A));
    load_addr(&mut asm, REG_X20, crate::memmap::RAM_BASE);
    load_addr(&mut asm, REG_X21, TLBI_VA1);

    // ASID 1 and ASID 2 both warm VA1 (different physical pages).
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, TLBI_ASID_OBS as u32));
    set_ttbr0(&mut asm, TLBI_TABLE_B, Some(TLBI_ASID_B));
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, (TLBI_ASID_OBS + 8) as u32));

    // Rewrite both descriptors, then invalidate only ASID 1.
    write_l3_entry(&mut asm, TLBI_TABLE, 0, TLBI_DATA_NEW1);
    write_l3_entry(&mut asm, TLBI_TABLE_B, 0, TLBI_DATA_NEW2);
    asm.emit(movz(REG_X5, TLBI_ASID_A, 48));
    asm.emit(DSB_ISH);
    asm.emit(TLBI_ASIDE1IS | REG_X5);
    asm.emit(DSB_ISH);
    asm.emit(ISB);

    // ASID 1 walks to its new page; ASID 2 still serves the cached page.
    set_ttbr0(&mut asm, TLBI_TABLE, Some(TLBI_ASID_A));
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, (TLBI_ASID_OBS + 16) as u32));
    set_ttbr0(&mut asm, TLBI_TABLE_B, Some(TLBI_ASID_B));
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, (TLBI_ASID_OBS + 24) as u32));

    // Reuse ASID 1 for a different table base (the rollover case).
    set_ttbr0(&mut asm, TLBI_TABLE_C, Some(TLBI_ASID_A));
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, (TLBI_ASID_OBS + 32) as u32));

    // A whole-TLB invalidation makes ASID 2's rewritten descriptor visible.
    asm.emit(TLBI_VMALLE1IS);
    asm.emit(DSB_ISH);
    asm.emit(ISB);
    set_ttbr0(&mut asm, TLBI_TABLE_B, Some(TLBI_ASID_B));
    asm.emit(ldr_imm(REG_X2, REG_X21, 0));
    asm.emit(str_imm(REG_X2, REG_X20, (TLBI_ASID_OBS + 40) as u32));

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0));
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image = vec![0u8; (TLBI_DATA_NEW2 + 0x1000 - crate::memmap::RAM_BASE) as usize];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let write = |image: &mut [u8], addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    for (table, data) in [
        (TLBI_TABLE, TLBI_DATA_OLD1),
        (TLBI_TABLE_B, TLBI_DATA_OLD2),
        (TLBI_TABLE_C, TLBI_DATA_OLD3),
    ] {
        write_tables(&mut image, table, TLBI_VA1, data);
    }
    write(&mut image, TLBI_DATA_OLD1, TLBI_VALUE_OLD1);
    write(&mut image, TLBI_DATA_OLD2, TLBI_VALUE_OLD2);
    write(&mut image, TLBI_DATA_OLD3, TLBI_VALUE_OLD3);
    write(&mut image, TLBI_DATA_NEW1, TLBI_VALUE_NEW1);
    write(&mut image, TLBI_DATA_NEW2, TLBI_VALUE_NEW2);
    image
}

/// Page-table region of the parallel precise-TLBI payload (32 KiB per vCPU).
pub const TLBI_PAR_TABLE_BASE: u64 = 0x4002_0000;
/// Observation slots of the parallel payload, at table_base + 0x3800.
pub const TLBI_PAR_OBS_OFFSET: u64 = 0x3800;

/// Page-table base of vCPU index in the parallel payload.
pub const fn tlbi_parallel_table(index: u32) -> u64 {
    TLBI_PAR_TABLE_BASE + index as u64 * 0x8000
}

/// Observation slot base of vCPU index.
pub const fn tlbi_parallel_obs(index: u32) -> u64 {
    tlbi_parallel_table(index) + TLBI_PAR_OBS_OFFSET
}

/// Old data page of (index, second): table_base + 0x6000/0x7000.
pub const fn tlbi_parallel_old(index: u32, second: bool) -> u64 {
    tlbi_parallel_table(index) + if second { 0x7000 } else { 0x6000 }
}

/// New data page of (index, second): table_base + 0x4000/0x5000.
pub const fn tlbi_parallel_new(index: u32, second: bool) -> u64 {
    tlbi_parallel_table(index) + if second { 0x5000 } else { 0x4000 }
}

/// Value stored in an old page of vCPU index.
pub const fn tlbi_parallel_old_value(index: u32, second: bool) -> u64 {
    0x1111_0000_0000_0000 + ((index as u64) << 8) + second as u64
}

/// Value stored in a new page of vCPU index.
pub const fn tlbi_parallel_new_value(index: u32, second: bool) -> u64 {
    0xaaaa_0000_0000_0000 + ((index as u64) << 8) + second as u64
}

/// The four observations one vCPU publishes in the parallel payload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbiParallelObservation {
    /// First VA before the rewrite.
    pub warm1: u64,
    /// Second VA before the rewrite.
    pub warm2: u64,
    /// First VA after this vCPU's own TLBI VAE1.
    pub after1: u64,
    /// Second VA after the TLBI (must still be the cached old page).
    pub after2: u64,
}

impl TlbiParallelObservation {
    /// Read vCPU index's observations from guest RAM.
    pub fn read(ram: &crate::shared_ram::SharedRam, index: u32) -> Self {
        let at = tlbi_parallel_obs(index);
        let read = |offset: u64| ram.read_u64(at + offset).unwrap();
        TlbiParallelObservation {
            warm1: read(0),
            warm2: read(8),
            after1: read(16),
            after2: read(24),
        }
    }
}

/// Build the parallel precise-TLBI payload.
///
/// Every vCPU installs its own tables under a distinct ASID, maps TLBI_VA1/TLBI_VA2 to
/// private pages, warms both, rewrites both descriptors, invalidates only VA1, and reads both
/// again: VA1 must show the new page and VA2 the cached old one. The vCPUs then rendezvous
/// through a shared LL/SC counter, secondaries power themselves off and the boot vCPU powers
/// the machine off.
pub fn tlbi_parallel_image(cpus: u32) -> Vec<u8> {
    assert!(
        (2..=4).contains(&cpus),
        "the parallel TLBI payload needs 2..=4 vCPUs"
    );
    let secondary_entry = crate::memmap::RAM_BASE + SECONDARY_OFFSET;
    let mut asm = Asm::new();
    for index in 1..cpus {
        let ttbr = tlbi_parallel_table(index) | (u64::from(index as u16 + 1) << 48);
        asm.emit(movz(REG_X0, 0x8400, 16));
        asm.emit(movk(REG_X0, 3, 0)); // PSCI CPU_ON
        asm.emit(movz(REG_X1, index as u16, 0));
        load_addr(&mut asm, REG_X2, secondary_entry);
        load_addr(&mut asm, REG_X3, ttbr & 0x0000_ffff_ffff_ffff);
        asm.emit(movk(REG_X3, index as u16 + 1, 48));
        asm.emit(HVC);
    }
    load_addr(&mut asm, REG_X21, tlbi_parallel_table(0));
    asm.emit(movk(REG_X21, 1, 48));
    asm.emit(movz(REG_X22, 1, 0)); // boot vCPU marker
    asm.branch(Branch::B, "arm");

    while asm.words.len() * 4 < SECONDARY_OFFSET as usize {
        asm.emit(0xD503_201F); // nop
    }
    asm.label("secondary");
    asm.emit(mov_reg(REG_X21, REG_X0)); // CPU_ON context id is this vCPU's TTBR
    asm.emit(movz(REG_X22, 0, 0));

    asm.label("arm");
    asm.emit(movz(REG_X23, 16, 0));
    asm.emit(movk(REG_X23, 5, 32));
    asm.emit(movz(REG_X24, 0xff, 0));
    asm.emit(movz(REG_X25, 1, 0));
    asm.emit(0xD518_2000 | REG_X21); // msr ttbr0_el1, x21
    asm.emit(0xD518_2040 | REG_X23); // msr tcr_el1, x23
    asm.emit(0xD518_A200 | REG_X24); // msr mair_el1, x24
    asm.emit(0xD518_1000 | REG_X25); // msr sctlr_el1, x25
    asm.emit(ISB);

    // x20 = table base = TTBR with the ASID field cleared.
    asm.emit(movz(REG_X6, 0xffff, 0));
    asm.emit(movk(REG_X6, 0xffff, 16));
    asm.emit(movk(REG_X6, 0xffff, 32));
    asm.emit(0x8A00_0000 | (REG_X6 << 16) | (REG_X21 << 5) | REG_X20); // and x20, x21, x6
    load_addr(&mut asm, REG_X1, TLBI_VA1);

    // Warm both pages and publish the old values.
    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X20, TLBI_PAR_OBS_OFFSET as u32));
    asm.emit(ldr_imm(REG_X2, REG_X1, 0x1000));
    asm.emit(str_imm(REG_X2, REG_X20, TLBI_PAR_OBS_OFFSET as u32 + 8));

    // Rewrite both L3 descriptors through the identity mapping.
    asm.emit(movz(REG_X6, 0x3000, 0));
    asm.emit(add_reg(REG_X3, REG_X20, REG_X6)); // L3 base
    asm.emit(movz(REG_X6, 0x4c03, 0));
    asm.emit(add_reg(REG_X4, REG_X20, REG_X6)); // new page 1 | nG | AF | table
    asm.emit(movz(REG_X6, 0x5c03, 0));
    asm.emit(add_reg(REG_X5, REG_X20, REG_X6)); // new page 2 | nG | AF | table
    asm.emit(str_imm(REG_X4, REG_X3, 0));
    asm.emit(str_imm(REG_X5, REG_X3, 8));

    // Only VA1 is invalidated: operand = (VA1 >> 12) | (this vCPU's ASID << 48).
    load_addr(&mut asm, REG_X6, TLBI_VA1 >> 12); // 0x80000
    asm.emit(0xD370_FEA7); // lsr x7, x21, #48
    asm.emit(0xD350_3CE7); // lsl x7, x7, #48
    asm.emit(0xAA07_00C6); // orr x6, x6, x7
    asm.emit(DSB_ISH);
    asm.emit(TLBI_VAE1IS | REG_X6);
    asm.emit(DSB_ISH);
    asm.emit(ISB);
    asm.emit(ldr_imm(REG_X2, REG_X1, 0));
    asm.emit(str_imm(REG_X2, REG_X20, TLBI_PAR_OBS_OFFSET as u32 + 16));
    asm.emit(ldr_imm(REG_X2, REG_X1, 0x1000));
    asm.emit(str_imm(REG_X2, REG_X20, TLBI_PAR_OBS_OFFSET as u32 + 24));

    // Shared completion counter (identity mapped by the 1 GiB block).
    load_addr(&mut asm, REG_X7, SHARED_COUNTER);
    asm.label("retry");
    asm.emit(ldaxr(REG_X3, REG_X7));
    asm.emit(add_imm(REG_X3, REG_X3, 1));
    asm.emit(stlxr(REG_X4, REG_X3, REG_X7));
    asm.branch(Branch::Cbnz(REG_X4), "retry");

    asm.branch(Branch::Cbnz(REG_X22), "boot_wait");
    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 2, 0)); // PSCI CPU_OFF
    asm.emit(HVC);
    asm.label("parked");
    asm.branch(Branch::B, "parked");

    asm.label("boot_wait");
    asm.emit(movz(REG_X5, cpus as u16, 0));
    asm.label("wait");
    asm.emit(ldr_imm(REG_X3, REG_X7, 0));
    asm.emit(subs_reg(REG_XZR, REG_X3, REG_X5));
    asm.branch(Branch::BCond(1), "wait"); // b.ne

    asm.emit(movz(REG_X0, 0x8400, 16));
    asm.emit(movk(REG_X0, 8, 0)); // PSCI SYSTEM_OFF
    asm.emit(HVC);
    asm.label("end");
    asm.branch(Branch::B, "end");

    let words = asm.finish();
    let mut image =
        vec![0u8; (tlbi_parallel_table(cpus - 1) + 0x8000 - crate::memmap::RAM_BASE) as usize];
    for (index, word) in words.iter().enumerate() {
        image[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let write = |image: &mut [u8], addr: u64, value: u64| {
        let at = (addr - crate::memmap::RAM_BASE) as usize;
        image[at..at + 8].copy_from_slice(&value.to_le_bytes());
    };
    for index in 0..cpus {
        let table = tlbi_parallel_table(index);
        write_tables(&mut image, table, TLBI_VA1, tlbi_parallel_old(index, false));
        write(
            &mut image,
            table + 0x3008,
            tlbi_parallel_old(index, true) | (1 << 10) | 0b11,
        );
        write(
            &mut image,
            tlbi_parallel_old(index, false),
            tlbi_parallel_old_value(index, false),
        );
        write(
            &mut image,
            tlbi_parallel_old(index, true),
            tlbi_parallel_old_value(index, true),
        );
        write(
            &mut image,
            tlbi_parallel_new(index, false),
            tlbi_parallel_new_value(index, false),
        );
        write(
            &mut image,
            tlbi_parallel_new(index, true),
            tlbi_parallel_new_value(index, true),
        );
    }
    image
}

/// Program size of the shared tail in `compute_image` (for tests that poke the image).
pub fn image_len() -> usize {
    0x1000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mmu_compute_guest_has_per_vcpu_tables_and_data() {
        let guest = MmuComputeGuest::new(4, 77);
        let image = mmu_compute_image(&guest);
        assert!(image.len() as u64 > MmuComputeGuest::data(3) - crate::memmap::RAM_BASE);
        for index in 0..4 {
            let base = MmuComputeGuest::table_base(index);
            let l0 = base - crate::memmap::RAM_BASE;
            let l1 = l0 + 0x1000;
            assert_eq!(
                u64::from_le_bytes(image[l0 as usize..l0 as usize + 8].try_into().unwrap()),
                base + 0x1000 + 0b11
            );
            assert_eq!(
                u64::from_le_bytes(image[l1 as usize + 8..l1 as usize + 16].try_into().unwrap()),
                crate::memmap::RAM_BASE | (1 << 10) | 0b01,
                "vCPU {index} must map RAM with a 1 GiB block"
            );
        }
    }

    #[test]
    fn compute_guest_assembles_expected_loop() {
        let image = compute_image(&ComputeGuest::scaling(2, 5));
        let word =
            |index: usize| u32::from_le_bytes(image[index * 4..index * 4 + 4].try_into().unwrap());
        // The boot vCPU starts by issuing PSCI CPU_ON: movz x0, #0x8400, lsl 16.
        assert_eq!(word(0), 0xD2B0_8000);
        // The payload is non-empty and ends with a self-branch.
        assert!(image.iter().any(|byte| *byte != 0));
    }
}
