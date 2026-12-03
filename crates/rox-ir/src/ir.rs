//! The IR data model: function, blocks, instructions, terminators, maps and guest state.
//!
//! # Shape
//!
//! A `Function` is a single-entry SSA region with block parameters (no phi nodes). Blocks and
//! values live in flat arenas; instructions also live in a flat arena and each block owns a
//! `Vec<InstId>`. Block parameters are values with `ValueDef::BlockParam`; every other value is
//! defined by exactly one instruction.
//!
//! Guest state is explicit: `GetState` reads a guest register/flag and `SetState` writes it.
//! There are no implicit "live" registers between instructions, which is what makes a state map
//! at an exit a complete description of the recovery point.
//!
//! Memory operations carry a `RecoveryMapId`; terminators carry a `StateMapId`. Both map tables
//! are owned by the function and are addressed by stable ids.
//!
//! # Mutation
//!
//! All mutation goes through validated operations on `Function` (`insert_inst`, `set_inst_kind`,
//! `remove_inst`, `move_inst`, `replace_all_uses`, `remove_block_param`) or through `Builder`.
//! Those operations maintain arena index stability and mark removed values as `Dead`; the verifier
//! then rejects any surviving use of a dead value. Structural malformations that the operations do
//! not prevent (wrong types, missing terminators, wrong branch arity) are reported by `verify`.

use alloc::string::String;
use alloc::vec::Vec;

use crate::constant::Constant;
use crate::error::{IrError, IrErrorKind};
use crate::id::{BlockId, InstId, RecoveryMapId, StateMapId, ValueId};
use crate::ty::{CondCode, FlagKind, Type};

/// An alias class for memory operations.
///
/// Guest memory is one class. Guest-context fields (the `CpuState` spill image) are a distinct
/// class so that constant folding, load/store reordering and DCE never conflate a guest load with
/// a state field. `Stack` is the host stack used for helper calls and return addresses.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AliasClass {
    /// Guest-visible memory (the identity-mapped guest address space).
    GuestMemory,
    /// A field of the guest `CpuState` context object.
    GuestContext,
    /// The host stack used by the runtime and return-address pairing.
    Stack,
}

impl AliasClass {
    /// Short name for the textual printer.
    pub const fn name(self) -> &'static str {
        match self {
            AliasClass::GuestMemory => "guest",
            AliasClass::GuestContext => "ctx",
            AliasClass::Stack => "stack",
        }
    }
}

/// Memory ordering attribute of a load or store.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum MemoryOrder {
    /// Ordinary access; may be reordered with other ordinary accesses.
    Relaxed,
    /// Acquire: no later access may move before it.
    Acquire,
    /// Release: no earlier access may move after it.
    Release,
    /// Acquire and release.
    AcqRel,
    /// Sequentially consistent.
    SeqCst,
}

impl MemoryOrder {
    /// Short name for the textual printer.
    pub const fn name(self) -> &'static str {
        match self {
            MemoryOrder::Relaxed => "relaxed",
            MemoryOrder::Acquire => "acquire",
            MemoryOrder::Release => "release",
            MemoryOrder::AcqRel => "acqrel",
            MemoryOrder::SeqCst => "seqcst",
        }
    }
}

/// Attributes of a guest-memory load or store.
///
/// `size` is the access size in bytes (1, 2, 4, 8, 16, 32 or 64). `signed` only applies to
/// loads. `align` is an optional power-of-two alignment promise no greater than `size`.
/// `recovery` names the recovery map that describes where live guest registers are when the
/// access faults.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemAttrs {
    /// Alias class of the access.
    pub alias: AliasClass,
    /// Access size in bytes.
    pub size: u8,
    /// Sign-extend a narrow load into an integer result.
    pub signed: bool,
    /// Ordering attribute.
    pub order: MemoryOrder,
    /// Optional alignment in bytes.
    pub align: Option<u8>,
    /// Recovery map for a precise fault at this site.
    pub recovery: RecoveryMapId,
}

impl MemAttrs {
    /// Builds relaxed, unsigned, unaligned attributes with the given size and recovery map.
    pub const fn new(size: u8, recovery: RecoveryMapId) -> Self {
        MemAttrs {
            alias: AliasClass::GuestMemory,
            size,
            signed: false,
            order: MemoryOrder::Relaxed,
            align: None,
            recovery,
        }
    }

    /// Marks the access signed (loads only).
    pub const fn signed(mut self) -> Self {
        self.signed = true;
        self
    }

    /// Sets the alias class.
    pub const fn alias(mut self, alias: AliasClass) -> Self {
        self.alias = alias;
        self
    }

    /// Sets the memory order.
    pub const fn order(mut self, order: MemoryOrder) -> Self {
        self.order = order;
        self
    }

    /// Sets the alignment promise.
    pub const fn align(mut self, align: u8) -> Self {
        self.align = Some(align);
        self
    }

    /// Whether `size` is one of the supported access sizes.
    pub const fn valid_size(size: u8) -> bool {
        matches!(size, 1 | 2 | 4 | 8 | 16 | 32 | 64)
    }
}

/// A guest-state key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum StateKey {
    /// Guest GPR x0..x30.
    Reg(u8),
    /// The guest stack pointer.
    Sp,
    /// Guest SIMD/FP register v0..v31, as an untyped 128-bit container.
    ///
    /// A V register is exactly the architectural 128-bit register: lane structure is a property
    /// of the operation, not of the state, so the canonical IR type is the scalar [`Type::I128`]
    /// and a vector-shaped view is an equal-width `bitcast` away. T2 uses this key for the
    /// 128-bit load/store class (LDR/STR Q, LDP/STP Q and the D/S/H/B low-lane forms); FP and
    /// SIMD arithmetic are not modelled yet. A `SetState` of a V key is how a load commits its
    /// result, exactly like a GPR write.
    V(u8),
    /// SVE vector register z0..z31.
    Z(u8),
    /// SVE predicate register p0..p15.
    P(u8),
    /// The NZCV flag tuple.
    Nzcv,
    /// The FP control register.
    Fpcr,
    /// The FP status register (the cumulative exception flags and, on newer cores, the
    /// cumulative saturation flag).
    ///
    /// Like [StateKey::Fpcr] this is an ordinary 32-bit state key. The IR models both registers
    /// in full so that a region can describe an FP environment read/write exactly; the FP
    /// *arithmetic* instructions do not name them, because the IR's floating-point semantics are
    /// fixed to the AArch64 default environment (see [crate::ir::FpBinaryOp]).
    Fpsr,
    /// The EL0 thread pointer register, TPIDR_EL0.
    ///
    /// This is the only system register the IR models. TLS code reads it with
    /// MRS xN, TPIDR_EL0 and writes it with MSR TPIDR_EL0, so a T2 region needs it as an
    /// ordinary state key rather than as a memory access. `SetState` accepts it so both the
    /// lifter and a runtime prologue can describe the context exactly.
    TpidrEl0,
}

impl StateKey {
    /// Whether the key names an architecturally valid guest location.
    pub const fn is_valid(self) -> bool {
        match self {
            StateKey::Reg(reg) => reg < 31,
            StateKey::Sp
            | StateKey::Nzcv
            | StateKey::Fpcr
            | StateKey::Fpsr
            | StateKey::TpidrEl0 => true,
            StateKey::V(reg) | StateKey::Z(reg) => reg < 32,
            StateKey::P(reg) => reg < 16,
        }
    }

    /// A short diagnostic name.
    pub fn name(self) -> String {
        match self {
            StateKey::Reg(reg) => alloc::format!("x{reg}"),
            StateKey::Sp => String::from("sp"),
            StateKey::V(reg) => alloc::format!("v{reg}"),
            StateKey::Z(reg) => alloc::format!("z{reg}"),
            StateKey::P(reg) => alloc::format!("p{reg}"),
            StateKey::Nzcv => String::from("nzcv"),
            StateKey::Fpcr => String::from("fpcr"),
            StateKey::Fpsr => String::from("fpsr"),
            StateKey::TpidrEl0 => String::from("tpidr_el0"),
        }
    }

    /// The canonical IR type used by `GetState` for this key.
    ///
    /// Guest V registers are untyped 128-bit containers; the canonical type is the scalar
    /// `i128` (never a lane-typed vector, so a V value can be loaded, stored and spilled without
    /// picking a lane shape). SVE Z registers keep the function's platform `z_type`.
    /// `Nzcv` reads are canonically `nzcv<unknown>`; setters accept any `nzcv` kind.
    pub fn ty(self, function: &Function) -> Option<Type> {
        if !self.is_valid() {
            return None;
        }
        match self {
            StateKey::Reg(_) | StateKey::Sp => Some(Type::I64),
            StateKey::V(_) => Some(Type::I128),
            StateKey::Z(_) => Some(function.z_type),
            StateKey::P(_) => Some(function.p_type),
            StateKey::Nzcv => Some(Type::nzcv_unknown()),
            StateKey::Fpcr | StateKey::Fpsr => Some(Type::I32),
            StateKey::TpidrEl0 => Some(Type::I64),
        }
    }
}

/// A set of guest-state keys that is live at an exit.
///
/// The verifier requires every exit's state map to name each key in this set exactly once. The
/// set is compact (four bitmaps and three booleans) and iterates in a deterministic order.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct LiveSet {
    gpr: u32,
    v: u32,
    z: u32,
    p: u16,
    nzcv: bool,
    fpcr: bool,
    fpsr: bool,
    tpidr_el0: bool,
}

impl LiveSet {
    /// The empty set.
    pub const fn empty() -> Self {
        LiveSet {
            gpr: 0,
            v: 0,
            z: 0,
            p: 0,
            nzcv: false,
            fpcr: false,
            fpsr: false,
            tpidr_el0: false,
        }
    }

    /// Every guest register, SP, NZCV, FPCR, FPSR and TPIDR_EL0.
    pub fn all() -> Self {
        let mut set = LiveSet::empty();
        for reg in 0..31u8 {
            set.insert(StateKey::Reg(reg));
        }
        set.insert(StateKey::Sp);
        for reg in 0..32u8 {
            set.insert(StateKey::V(reg));
            set.insert(StateKey::Z(reg));
        }
        for reg in 0..16u8 {
            set.insert(StateKey::P(reg));
        }
        set.insert(StateKey::Nzcv);
        set.insert(StateKey::Fpcr);
        set.insert(StateKey::Fpsr);
        set.insert(StateKey::TpidrEl0);
        set
    }

    /// Inserts a key. Returns `true` when the key was newly inserted; invalid keys are ignored.
    pub fn insert(&mut self, key: StateKey) -> bool {
        match key {
            StateKey::Reg(reg) if reg < 31 => insert_bit32(&mut self.gpr, reg as u32),
            StateKey::Sp => insert_bit32(&mut self.gpr, 31),
            StateKey::V(reg) if reg < 32 => insert_bit32(&mut self.v, reg as u32),
            StateKey::Z(reg) if reg < 32 => insert_bit32(&mut self.z, reg as u32),
            StateKey::P(reg) if reg < 16 => {
                let mask = 1u16 << reg;
                if self.p & mask != 0 {
                    false
                } else {
                    self.p |= mask;
                    true
                }
            }
            StateKey::Nzcv => {
                let old = self.nzcv;
                self.nzcv = true;
                !old
            }
            StateKey::Fpcr => {
                let old = self.fpcr;
                self.fpcr = true;
                !old
            }
            StateKey::Fpsr => {
                let old = self.fpsr;
                self.fpsr = true;
                !old
            }
            StateKey::TpidrEl0 => {
                let old = self.tpidr_el0;
                self.tpidr_el0 = true;
                !old
            }
            _ => false,
        }
    }

    /// Inserts a key and returns the modified set (builder ergonomics).
    pub fn with(mut self, key: StateKey) -> Self {
        self.insert(key);
        self
    }

    /// Whether the set contains a key.
    pub fn contains(&self, key: StateKey) -> bool {
        match key {
            StateKey::Reg(reg) if reg < 31 => self.gpr & (1 << reg) != 0,
            StateKey::Sp => self.gpr & (1 << 31) != 0,
            StateKey::V(reg) if reg < 32 => self.v & (1 << reg) != 0,
            StateKey::Z(reg) if reg < 32 => self.z & (1 << reg) != 0,
            StateKey::P(reg) if reg < 16 => self.p & (1 << reg) != 0,
            StateKey::Nzcv => self.nzcv,
            StateKey::Fpcr => self.fpcr,
            StateKey::Fpsr => self.fpsr,
            StateKey::TpidrEl0 => self.tpidr_el0,
            _ => false,
        }
    }

    /// Number of keys in the set.
    pub fn len(&self) -> usize {
        self.gpr.count_ones() as usize
            + self.v.count_ones() as usize
            + self.z.count_ones() as usize
            + self.p.count_ones() as usize
            + usize::from(self.nzcv)
            + usize::from(self.fpcr)
            + usize::from(self.fpsr)
            + usize::from(self.tpidr_el0)
    }

    /// Whether the set is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterates keys in a deterministic order: x0..x30, sp, v0..v31, z0..z31, p0..p15, nzcv,
    /// fpcr, fpsr, tpidr_el0.
    pub fn iter(&self) -> LiveKeys<'_> {
        LiveKeys {
            set: self,
            stage: 0,
            index: 0,
        }
    }
}

fn insert_bit32(field: &mut u32, bit: u32) -> bool {
    let mask = 1u32 << bit;
    if *field & mask != 0 {
        false
    } else {
        *field |= mask;
        true
    }
}

impl FromIterator<StateKey> for LiveSet {
    fn from_iter<T: IntoIterator<Item = StateKey>>(iter: T) -> Self {
        let mut set = LiveSet::empty();
        for key in iter {
            set.insert(key);
        }
        set
    }
}

/// Iterator over a `LiveSet`.
#[derive(Clone, Debug)]
pub struct LiveKeys<'a> {
    set: &'a LiveSet,
    stage: u8,
    index: u32,
}

impl Iterator for LiveKeys<'_> {
    type Item = StateKey;

    fn next(&mut self) -> Option<StateKey> {
        loop {
            match self.stage {
                0 => {
                    while self.index < 32 {
                        let index = self.index;
                        self.index += 1;
                        let key = if index == 31 {
                            StateKey::Sp
                        } else {
                            StateKey::Reg(index as u8)
                        };
                        if self.set.contains(key) {
                            return Some(key);
                        }
                    }
                    self.stage = 1;
                    self.index = 0;
                }
                1 => {
                    while self.index < 32 {
                        let index = self.index;
                        self.index += 1;
                        let key = StateKey::V(index as u8);
                        if self.set.contains(key) {
                            return Some(key);
                        }
                    }
                    self.stage = 2;
                    self.index = 0;
                }
                2 => {
                    while self.index < 32 {
                        let index = self.index;
                        self.index += 1;
                        let key = StateKey::Z(index as u8);
                        if self.set.contains(key) {
                            return Some(key);
                        }
                    }
                    self.stage = 3;
                    self.index = 0;
                }
                3 => {
                    while self.index < 16 {
                        let index = self.index;
                        self.index += 1;
                        let key = StateKey::P(index as u8);
                        if self.set.contains(key) {
                            return Some(key);
                        }
                    }
                    self.stage = 4;
                }
                4 => {
                    self.stage = 5;
                    if self.set.nzcv {
                        return Some(StateKey::Nzcv);
                    }
                }
                5 => {
                    self.stage = 6;
                    if self.set.fpcr {
                        return Some(StateKey::Fpcr);
                    }
                }
                6 => {
                    self.stage = 7;
                    if self.set.fpsr {
                        return Some(StateKey::Fpsr);
                    }
                }
                7 => {
                    self.stage = 8;
                    if self.set.tpidr_el0 {
                        return Some(StateKey::TpidrEl0);
                    }
                }
                _ => return None,
            }
        }
    }
}

/// Where a live guest register lives at an exit or fault.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateLocation {
    /// The value is already in its architectural home (guest state memory).
    Home,
    /// The value is held in an SSA value.
    Value(ValueId),
}

/// One entry of a state or recovery map.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateEntry {
    /// The guest-state location.
    pub key: StateKey,
    /// Where the live value is.
    pub location: StateLocation,
}

impl StateEntry {
    /// Builds an entry.
    pub const fn new(key: StateKey, location: StateLocation) -> Self {
        StateEntry { key, location }
    }

    /// An entry that leaves the key in its architectural home.
    pub const fn home(key: StateKey) -> Self {
        StateEntry {
            key,
            location: StateLocation::Home,
        }
    }

    /// An entry that maps the key to an SSA value.
    pub const fn value(key: StateKey, value: ValueId) -> Self {
        StateEntry {
            key,
            location: StateLocation::Value(value),
        }
    }
}

/// The state map attached to an exit: what value holds each live guest register.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct StateMap {
    entries: Vec<StateEntry>,
}

impl StateMap {
    /// An empty map.
    pub const fn new() -> Self {
        StateMap {
            entries: Vec::new(),
        }
    }

    /// A map from explicit entries.
    pub fn from_entries(entries: Vec<StateEntry>) -> Self {
        StateMap { entries }
    }

    /// A map that leaves every live key in its architectural home.
    pub fn all_home(live: &LiveSet) -> Self {
        let mut map = StateMap::new();
        for key in live.iter() {
            map.entries.push(StateEntry::home(key));
        }
        map
    }

    /// Appends an entry.
    pub fn push(&mut self, entry: StateEntry) {
        self.entries.push(entry);
    }

    /// The entries.
    pub fn entries(&self) -> &[StateEntry] {
        &self.entries
    }

    /// Mutable entries, for rewrites that preserve the map's invariants.
    pub fn entries_mut(&mut self) -> &mut Vec<StateEntry> {
        &mut self.entries
    }

    /// Whether the map already names the key.
    pub fn contains(&self, key: StateKey) -> bool {
        self.entries.iter().any(|entry| entry.key == key)
    }

    /// Look up an entry by key.
    pub fn get(&self, key: StateKey) -> Option<&StateEntry> {
        self.entries.iter().find(|entry| entry.key == key)
    }
}

/// The recovery map attached to a faulting memory operation.
///
/// Recovery maps name the guest PC and the location of live guest registers at the fault. They do
/// not need to cover every exit-live register: only the registers live at that memory operation.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct RecoveryMap {
    /// Guest PC to report for a fault at the mapped site.
    pub guest_pc: u64,
    entries: Vec<StateEntry>,
}

impl RecoveryMap {
    /// An empty map at `guest_pc`.
    pub const fn new(guest_pc: u64) -> Self {
        RecoveryMap {
            guest_pc,
            entries: Vec::new(),
        }
    }

    /// A map from explicit entries.
    pub fn from_entries(guest_pc: u64, entries: Vec<StateEntry>) -> Self {
        RecoveryMap { guest_pc, entries }
    }

    /// Appends an entry.
    pub fn push(&mut self, entry: StateEntry) {
        self.entries.push(entry);
    }

    /// The entries.
    pub fn entries(&self) -> &[StateEntry] {
        &self.entries
    }

    /// Mutable entries, for rewrites that preserve the map's invariants.
    pub fn entries_mut(&mut self) -> &mut Vec<StateEntry> {
        &mut self.entries
    }
}

/// An integer binary operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BinOp {
    /// Wrapping addition.
    Add,
    /// Wrapping subtraction.
    Sub,
    /// Wrapping multiplication.
    Mul,
    /// Signed division. Division by zero yields zero.
    SDiv,
    /// Unsigned division. Division by zero yields zero.
    UDiv,
    /// Signed remainder. A zero divisor yields zero.
    SRem,
    /// Unsigned remainder. A zero divisor yields zero.
    URem,
    /// Signed high multiply.
    ///
    /// Both operands are sign-extended to twice the result width, multiplied exactly, and the
    /// high half of the two's-complement product is returned at the result width. This is A64
    /// SMULH, and it is exact at every width from 1 to 64. At width `w` it computes
    /// `(sext(a, w) * sext(b, w)) >> w`, truncated back to `w` bits.
    SMulHigh,
    /// Unsigned high multiply.
    ///
    /// Both operands are zero-extended to twice the result width, multiplied exactly, and the
    /// high half of the product is returned at the result width. This is A64 UMULH, and it is
    /// exact at every width from 1 to 64. At width `w` it computes `(a * b) >> w`, truncated
    /// back to `w` bits.
    UMulHigh,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
}

impl BinOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            BinOp::Add => "add",
            BinOp::Sub => "sub",
            BinOp::Mul => "mul",
            BinOp::SDiv => "sdiv",
            BinOp::UDiv => "udiv",
            BinOp::SRem => "srem",
            BinOp::URem => "urem",
            BinOp::SMulHigh => "smulh",
            BinOp::UMulHigh => "umulh",
            BinOp::And => "and",
            BinOp::Or => "or",
            BinOp::Xor => "xor",
        }
    }
}

/// An integer unary operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum UnaryOp {
    /// Bitwise complement.
    Not,
    /// Two's-complement negation.
    Neg,
    /// Count leading zeros at the operand width.
    ///
    /// The result has the same type as the operand, so `clz(0)` is the width itself (`i32` zero
    /// yields 32, `i64` zero yields 64). This is A64 CLZ.
    Clz,
    /// Reverse the bit order of the operand across its whole type width.
    ///
    /// The least significant bit becomes the most significant bit of the type, and the result
    /// has the operand's type. This is A64 RBIT.
    Rbit,
}

impl UnaryOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            UnaryOp::Not => "not",
            UnaryOp::Neg => "neg",
            UnaryOp::Clz => "clz",
            UnaryOp::Rbit => "rbit",
        }
    }
}

/// A lane width for the 128-bit integer vector operations.
///
/// These are the A64 NEON element sizes: `.8b`/`.16b`, `.4h`/`.8h`, `.2s`/`.4s` and `.1d`/`.2d`.
/// The lane belongs to the *operation*, not to the value: a V register is untyped `i128` state
/// ([`Type::I128`]), so only the operation consuming it gives the bits a lane structure.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorLane {
    /// 8-bit lanes.
    B,
    /// 16-bit lanes.
    H,
    /// 32-bit lanes.
    S,
    /// 64-bit lanes.
    D,
}

impl VectorLane {
    /// Lane width in bits.
    pub const fn bits(self) -> u16 {
        match self {
            VectorLane::B => 8,
            VectorLane::H => 16,
            VectorLane::S => 32,
            VectorLane::D => 64,
        }
    }

    /// Lanes in a 128-bit container.
    pub const fn lanes(self) -> u16 {
        128 / self.bits()
    }

    /// The scalar integer type one lane is carried in, i.e. the type a broadcast source has.
    pub const fn int_type(self) -> Type {
        match self {
            VectorLane::B => Type::I8,
            VectorLane::H => Type::I16,
            VectorLane::S => Type::I32,
            VectorLane::D => Type::I64,
        }
    }

    /// Short lower-case name used by the textual printer.
    pub const fn name(self) -> &'static str {
        match self {
            VectorLane::B => "b",
            VectorLane::H => "h",
            VectorLane::S => "s",
            VectorLane::D => "d",
        }
    }
}

/// A lane-wise 128-bit integer vector binary operation.
///
/// The operations fall into three groups:
///
/// * **Wrapping.** `Add`, `Sub` and `Mul` wrap within each lane of the operation's
///   [`VectorLane`]. `Mul` exists only at 8-, 16- and 32-bit lanes because A64 encodes no
///   64-bit lane `MUL`.
/// * **Bitwise.** `And`, `Orr` and `Eor` are bitwise over the whole 128-bit container and are
///   therefore lane-independent (the canonical lane for them is [`VectorLane::B`], and the
///   printer omits the suffix).
/// * **Lane-typed integer arithmetic.** `Smax`/`Umax`/`Smin`/`Umin` compare the lane's signed
///   or unsigned value and copy the selected operand unchanged; `Sabd`/`Uabd` are the absolute
///   difference, which always fits the lane so it never saturates; `Sqadd`/`Uqadd`/`Sqsub`/
///   `Uqsub` are the saturating add/subtract forms; and `Shadd`/`Uhadd`/`Shsub`/`Uhsub`/
///   `Srhadd`/`Urhadd` are the halving (rounding) add/subtract forms, which compute
///   `(a + b) >> 1` (plus the rounding one) in one extra bit of precision and truncate back to
///   the lane.
///
/// The operation set is exactly the A64 NEON three-same integer arithmetic subset that T2
/// lowers. A64 encodes the halving, minimum/maximum and absolute-difference forms only at 8-,
/// 16- and 32-bit lanes; [`VectorBinOp::supports_lane`] states that restriction, so a 64-bit
/// lane `Mul`/`Smax`/`Sabd`/`Shadd` is malformed IR rather than an emulated operation.
/// Compares, shifts, permutations, reductions and the by-element multiply forms are separate
/// [`InstKind`] forms.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorBinOp {
    /// Wrapping lane-wise addition.
    Add,
    /// Wrapping lane-wise subtraction.
    Sub,
    /// Wrapping lane-wise multiply, keeping the low half of each lane's product.
    Mul,
    /// Bitwise and of the whole container.
    And,
    /// Bitwise or of the whole container.
    Orr,
    /// Bitwise exclusive or of the whole container.
    Eor,
    /// Signed lane-wise maximum.
    Smax,
    /// Unsigned lane-wise maximum.
    Umax,
    /// Signed lane-wise minimum.
    Smin,
    /// Unsigned lane-wise minimum.
    Umin,
    /// Signed lane-wise absolute difference (`max(a, b) - min(a, b)`).
    Sabd,
    /// Unsigned lane-wise absolute difference.
    Uabd,
    /// Signed saturating lane-wise addition.
    Sqadd,
    /// Unsigned saturating lane-wise addition.
    Uqadd,
    /// Signed saturating lane-wise subtraction.
    Sqsub,
    /// Unsigned saturating lane-wise subtraction.
    Uqsub,
    /// Signed halving lane-wise addition: `(a + b) >> 1`, arithmetic.
    Shadd,
    /// Unsigned halving lane-wise addition: `(a + b) >> 1`, logical.
    Uhadd,
    /// Signed halving lane-wise subtraction: `(a - b) >> 1`, arithmetic.
    Shsub,
    /// Unsigned halving lane-wise subtraction: `(a - b) >> 1`, logical.
    Uhsub,
    /// Signed rounding halving addition: `(a + b + 1) >> 1`, arithmetic.
    Srhadd,
    /// Unsigned rounding halving addition: `(a + b + 1) >> 1`, logical.
    Urhadd,
}

impl VectorBinOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VectorBinOp::Add => "vadd",
            VectorBinOp::Sub => "vsub",
            VectorBinOp::Mul => "vmul",
            VectorBinOp::And => "vand",
            VectorBinOp::Orr => "vorr",
            VectorBinOp::Eor => "veor",
            VectorBinOp::Smax => "vsmax",
            VectorBinOp::Umax => "vumax",
            VectorBinOp::Smin => "vsmin",
            VectorBinOp::Umin => "vumin",
            VectorBinOp::Sabd => "vsabd",
            VectorBinOp::Uabd => "vuabd",
            VectorBinOp::Sqadd => "vsqadd",
            VectorBinOp::Uqadd => "vuqadd",
            VectorBinOp::Sqsub => "vsqsub",
            VectorBinOp::Uqsub => "vuqsub",
            VectorBinOp::Shadd => "vshadd",
            VectorBinOp::Uhadd => "vuhadd",
            VectorBinOp::Shsub => "vshsub",
            VectorBinOp::Uhsub => "vuhsub",
            VectorBinOp::Srhadd => "vsrhadd",
            VectorBinOp::Urhadd => "vurhadd",
        }
    }

    /// Whether the operation is lane-wise (as opposed to bitwise over the whole container).
    pub const fn is_lane_wise(self) -> bool {
        !matches!(self, VectorBinOp::And | VectorBinOp::Orr | VectorBinOp::Eor)
    }

    /// Whether the operation is one of the signed/unsigned extreme forms.
    pub const fn is_extreme(self) -> bool {
        matches!(
            self,
            VectorBinOp::Smax | VectorBinOp::Umax | VectorBinOp::Smin | VectorBinOp::Umin
        )
    }

    /// Whether the operation saturates instead of wrapping.
    pub const fn is_saturating(self) -> bool {
        matches!(
            self,
            VectorBinOp::Sqadd | VectorBinOp::Uqadd | VectorBinOp::Sqsub | VectorBinOp::Uqsub
        )
    }

    /// Whether the operation halves after the add or subtract.
    pub const fn is_halving(self) -> bool {
        matches!(
            self,
            VectorBinOp::Shadd
                | VectorBinOp::Uhadd
                | VectorBinOp::Shsub
                | VectorBinOp::Uhsub
                | VectorBinOp::Srhadd
                | VectorBinOp::Urhadd
        )
    }

    /// Whether the operation is one of the signed forms (the extreme, saturating and halving
    /// forms come in signed/unsigned pairs; the arithmetic and bitwise operations have no
    /// signedness).
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            VectorBinOp::Smax
                | VectorBinOp::Smin
                | VectorBinOp::Sabd
                | VectorBinOp::Sqadd
                | VectorBinOp::Sqsub
                | VectorBinOp::Shadd
                | VectorBinOp::Shsub
                | VectorBinOp::Srhadd
        )
    }

    /// Whether A64 encodes this operation at `lane`.
    ///
    /// The halving, minimum/maximum, absolute-difference and multiply forms exist only at 8-,
    /// 16- and 32-bit lanes; the wrapping add/subtract, the bitwise forms and the saturating
    /// add/subtract also exist at 64-bit lanes.
    pub const fn supports_lane(self, lane: VectorLane) -> bool {
        match self {
            VectorBinOp::Mul
            | VectorBinOp::Smax
            | VectorBinOp::Umax
            | VectorBinOp::Smin
            | VectorBinOp::Umin
            | VectorBinOp::Sabd
            | VectorBinOp::Uabd
            | VectorBinOp::Shadd
            | VectorBinOp::Uhadd
            | VectorBinOp::Shsub
            | VectorBinOp::Uhsub
            | VectorBinOp::Srhadd
            | VectorBinOp::Urhadd => !matches!(lane, VectorLane::D),
            VectorBinOp::Add
            | VectorBinOp::Sub
            | VectorBinOp::And
            | VectorBinOp::Orr
            | VectorBinOp::Eor
            | VectorBinOp::Sqadd
            | VectorBinOp::Uqadd
            | VectorBinOp::Sqsub
            | VectorBinOp::Uqsub => true,
        }
    }
}

/// A whole-container reduction over every live lane (A64 `ADDV`, `SMAXV`, `UMAXV`, `SMINV`,
/// `UMINV`).
///
/// The reduction reads the low 64 bits of its container when the operation's `q` is false and
/// all 128 bits when it is true, and produces **one lane**: `Addv` wraps within the lane, and
/// the four extreme forms compare the lane's signed or unsigned value. The result type is the
/// lane's scalar integer type ([crate::ir::VectorLane::int_type]); the architectural write is
/// that value zero-extended into the whole V register, which the lifter states as a separate
/// zero-extending [`InstKind::Cast`] so that this operation stays a pure lane computation.
///
/// A64 encodes the reductions only at 8-, 16- and 32-bit lanes, and a 32-bit reduction only
/// with the full 128-bit container, so a 64-bit lane reduction is malformed IR.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorReduceOp {
    /// Wrapping sum of every lane.
    Addv,
    /// Signed maximum of every lane.
    Smaxv,
    /// Unsigned maximum of every lane.
    Umaxv,
    /// Signed minimum of every lane.
    Sminv,
    /// Unsigned minimum of every lane.
    Uminv,
}

impl VectorReduceOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VectorReduceOp::Addv => "vaddv",
            VectorReduceOp::Smaxv => "vsmaxv",
            VectorReduceOp::Umaxv => "vumaxv",
            VectorReduceOp::Sminv => "vsminv",
            VectorReduceOp::Uminv => "vuminv",
        }
    }

    /// Whether the reduction is a maximum or a minimum rather than a sum.
    pub const fn is_extreme(self) -> bool {
        !matches!(self, VectorReduceOp::Addv)
    }

    /// Whether the comparison is signed. `Addv` is neither.
    pub const fn is_signed(self) -> bool {
        matches!(self, VectorReduceOp::Smaxv | VectorReduceOp::Sminv)
    }

    /// Whether A64 encodes this reduction at `lane`.
    ///
    /// Every reduction form exists at 8-, 16- and 32-bit lanes only; there is no `.2d` (or
    /// `.1d`) across-lane integer reduction.
    pub const fn supports_lane(self, lane: VectorLane) -> bool {
        !matches!(lane, VectorLane::D)
    }
}

/// A pairwise (horizontal) lane operation over adjacent lanes (A64 `ADDP`, `UMAXP`, `UMINP`,
/// `SMAXP`, `SMINP`).
///
/// The pairing is defined over each source container separately: result lane `i` of the low half
/// is `op(lhs[2i], lhs[2i+1])`, and result lane `i` of the high half is
/// `op(rhs[2i], rhs[2i+1])`. With `q = false` only the low 64 bits of each source take part and
/// the high 64 bits of the result are zero, so each source contributes `lanes / 4` result lanes.
///
/// Every operation is commutative, so the order inside one pair is not observable. `Add` wraps
/// within the lane; `Smax`/`Smin` compare the lane's signed value and `Umax`/`Umin` its
/// unsigned value, and the selected operand's bits are copied unchanged (which is why signed and
/// unsigned maximum/minimum agree on ties).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorPairwiseOp {
    /// Wrapping pairwise addition.
    Add,
    /// Signed pairwise maximum.
    Smax,
    /// Unsigned pairwise maximum.
    Umax,
    /// Signed pairwise minimum.
    Smin,
    /// Unsigned pairwise minimum.
    Umin,
}

impl VectorPairwiseOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VectorPairwiseOp::Add => "vaddp",
            VectorPairwiseOp::Smax => "vsmaxp",
            VectorPairwiseOp::Umax => "vumaxp",
            VectorPairwiseOp::Smin => "vsminp",
            VectorPairwiseOp::Umin => "vuminp",
        }
    }

    /// Whether the comparison is signed. `Add` is neither.
    pub const fn is_signed(self) -> bool {
        matches!(self, VectorPairwiseOp::Smax | VectorPairwiseOp::Smin)
    }

    /// Whether the operation is a maximum or a minimum rather than an addition.
    pub const fn is_extreme(self) -> bool {
        !matches!(self, VectorPairwiseOp::Add)
    }
}

/// A whole-container lane permutation (A64 `ZIP1`/`ZIP2`/`UZP1`/`UZP2`/`TRN1`/`TRN2`).
///
/// The operation is defined over the concatenation of the two source containers, using the lane
/// width it is paired with. `ZIP1`/`ZIP2` interleave the low/high halves, `UZP1`/`UZP2` take the
/// even/odd elements, and `TRN1`/`TRN2` interleave the even/odd element pairs.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorPermuteOp {
    /// Interleave the low halves of both sources.
    Zip1,
    /// Interleave the high halves of both sources.
    Zip2,
    /// Even elements of both sources.
    Uzp1,
    /// Odd elements of both sources.
    Uzp2,
    /// Even element pairs, interleaved.
    Trn1,
    /// Odd element pairs, interleaved.
    Trn2,
}

impl VectorPermuteOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VectorPermuteOp::Zip1 => "vzip1",
            VectorPermuteOp::Zip2 => "vzip2",
            VectorPermuteOp::Uzp1 => "vuzp1",
            VectorPermuteOp::Uzp2 => "vuzp2",
            VectorPermuteOp::Trn1 => "vtrn1",
            VectorPermuteOp::Trn2 => "vtrn2",
        }
    }
}

/// A shift by an immediate applied independently to every lane of a 128-bit container.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum VectorShiftOp {
    /// Shift every lane left.
    Shl,
    /// Shift every lane right, shifting in zeros.
    Ushr,
    /// Shift every lane right, replicating the lane's sign bit.
    Sshr,
    /// Shift every lane right and insert the result below the destination's retained high bits.
    Sri,
}

impl VectorShiftOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            VectorShiftOp::Shl => "vshl",
            VectorShiftOp::Ushr => "vushr",
            VectorShiftOp::Sshr => "vsshr",
            VectorShiftOp::Sri => "vsri",
        }
    }
}

/// A shift operation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ShiftOp {
    /// Logical shift left. Amounts at or above the width yield zero.
    Shl,
    /// Logical shift right. Amounts at or above the width yield zero.
    Lshr,
    /// Arithmetic shift right. Amounts at or above the width yield the sign fill.
    Ashr,
}

impl ShiftOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            ShiftOp::Shl => "shl",
            ShiftOp::Lshr => "lshr",
            ShiftOp::Ashr => "ashr",
        }
    }
}

/// A rotate operation. Amounts are taken modulo the width.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum RotateOp {
    /// Rotate left.
    Rotl,
    /// Rotate right.
    Rotr,
}

impl RotateOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            RotateOp::Rotl => "rotl",
            RotateOp::Rotr => "rotr",
        }
    }
}

/// An integer comparison predicate.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CmpPred {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Signed less than.
    Slt,
    /// Signed less than or equal.
    Sle,
    /// Signed greater than.
    Sgt,
    /// Signed greater than or equal.
    Sge,
    /// Unsigned less than.
    Ult,
    /// Unsigned less than or equal.
    Ule,
    /// Unsigned greater than.
    Ugt,
    /// Unsigned greater than or equal.
    Uge,
}

impl CmpPred {
    /// Mnemonic suffix.
    pub const fn name(self) -> &'static str {
        match self {
            CmpPred::Eq => "eq",
            CmpPred::Ne => "ne",
            CmpPred::Slt => "slt",
            CmpPred::Sle => "sle",
            CmpPred::Sgt => "sgt",
            CmpPred::Sge => "sge",
            CmpPred::Ult => "ult",
            CmpPred::Ule => "ule",
            CmpPred::Ugt => "ugt",
            CmpPred::Uge => "uge",
        }
    }

    /// Whether the predicate is signed.
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            CmpPred::Slt | CmpPred::Sle | CmpPred::Sgt | CmpPred::Sge
        )
    }
}

/// A width-changing conversion.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CastOp {
    /// Zero extend.
    Zext,
    /// Sign extend.
    Sext,
    /// Truncate.
    Trunc,
}

impl CastOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            CastOp::Zext => "zext",
            CastOp::Sext => "sext",
            CastOp::Trunc => "trunc",
        }
    }
}

/// A scalar floating-point unary operation.
///
/// The operand and the result have the same type, which is [Type::F32] or [Type::F64]. Every
/// form is defined by the AArch64 pseudocode under the **default** FP environment: round to
/// nearest (ties to even), no flush-to-zero, no default NaN. `Abs` and `Neg` are sign-bit
/// operations and never raise an exception; `Sqrt` is correctly rounded (including
/// `sqrt(-0.0) = -0.0`, `sqrt(+inf) = +inf` and a negative non-zero operand producing the
/// default NaN).
///
/// The rounding-to-integral forms are the A64 `FRINT*` family: they round to an integral
/// value, preserve the sign of a zero result, leave an infinity unchanged and quieten a NaN
/// with its payload (they never produce the default NaN). [FpUnaryOp::RoundX] and
/// [FpUnaryOp::RoundI] use the current rounding mode, which the IR fixes to round-to-nearest
/// ties-to-even; under that environment they produce the same numeric result as
/// [FpUnaryOp::RoundN]. The two differ from it only in the FPSR inexact flag, which these IR
/// operations do not maintain.
///
/// The estimates are the architected A64 `FRECPE`/`FRSQRTE`/`FRECPX` results: the first two
/// are the 8-bit table estimates (not correctly rounded reciprocals) and the third zeroes the
/// fractional part and inverts the exponent, so it is the exact power of two used by the
/// reciprocal-refinement idioms.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpUnaryOp {
    /// Absolute value (sign bit cleared).
    Abs,
    /// Negation (sign bit flipped, including for NaNs).
    Neg,
    /// Square root.
    Sqrt,
    /// Round to integral, ties to even (`FRINTN`).
    RoundN,
    /// Round to integral toward `+infinity` (`FRINTP`).
    RoundP,
    /// Round to integral toward `-infinity` (`FRINTM`).
    RoundM,
    /// Round to integral toward zero (`FRINTZ`).
    RoundZ,
    /// Round to integral, ties away from zero (`FRINTA`).
    RoundA,
    /// Round to integral using the current rounding mode, signalling inexact (`FRINTX`).
    RoundX,
    /// Round to integral using the current rounding mode (`FRINTI`).
    RoundI,
    /// Reciprocal estimate (`FRECPE`).
    Recpe,
    /// Reciprocal square-root estimate (`FRSQRTE`).
    Rsqrte,
    /// Reciprocal exponent (`FRECPX`).
    Recpx,
}

impl FpUnaryOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            FpUnaryOp::Abs => "fabs",
            FpUnaryOp::Neg => "fneg",
            FpUnaryOp::Sqrt => "fsqrt",
            FpUnaryOp::RoundN => "frintn",
            FpUnaryOp::RoundP => "frintp",
            FpUnaryOp::RoundM => "frintm",
            FpUnaryOp::RoundZ => "frintz",
            FpUnaryOp::RoundA => "frinta",
            FpUnaryOp::RoundX => "frintx",
            FpUnaryOp::RoundI => "frinti",
            FpUnaryOp::Recpe => "frecpe",
            FpUnaryOp::Rsqrte => "frsqrte",
            FpUnaryOp::Recpx => "frecpx",
        }
    }

    /// Whether the operation has a defined packed [Type::V128_F16] form.
    ///
    /// Only these three are exact through a binary32 evaluation: `Abs` and `Neg` are sign-bit
    /// operations and `Sqrt` is correctly rounded at binary32's 24-bit precision, which is at
    /// least the `2 * 11 + 2` bits a single rounding to binary16 needs.
    pub const fn supports_half(self) -> bool {
        matches!(self, FpUnaryOp::Abs | FpUnaryOp::Neg | FpUnaryOp::Sqrt)
    }

    /// Whether the operation has a defined scalar [Type::F16] form.
    ///
    /// This is [FpUnaryOp::supports_half] plus the rounding-to-integral family. Every `FRINT*`
    /// result for a binary16 input is an integral value that binary16 can represent whenever the
    /// input is finite, so evaluating it in binary32 (an exact widening) and narrowing the
    /// integral result is exact: the single binary16 rounding only ever sees a value binary16
    /// already represents. A NaN is quietened with its payload, an infinity and a signed zero
    /// are preserved, exactly as the architecture specifies.
    ///
    /// The packed forms stay restricted to [FpUnaryOp::supports_half]; the lifter decomposes a
    /// packed `FRINT` into one scalar operation per lane rather than claiming a packed IR form
    /// the backend does not have.
    pub const fn supports_half_scalar(self) -> bool {
        self.supports_half() || self.is_rounding()
    }

    /// Whether the operation is one of the rounding-to-integral forms.
    pub const fn is_rounding(self) -> bool {
        matches!(
            self,
            FpUnaryOp::RoundN
                | FpUnaryOp::RoundP
                | FpUnaryOp::RoundM
                | FpUnaryOp::RoundZ
                | FpUnaryOp::RoundA
                | FpUnaryOp::RoundX
                | FpUnaryOp::RoundI
        )
    }
}

/// A scalar floating-point binary operation.
///
/// Both operands and the result have the same type ([Type::F32] or [Type::F64]). All forms are
/// defined under the AArch64 default FP environment, and the min/max forms differ from a naive
/// host `min`/`max` in exactly the ways AArch64 specifies:
///
/// * `Min`/`Max` are **NaN-propagating** (FMIN/FMAX): if either operand is a NaN the result
///   is that NaN (a signalling NaN first, then the first quiet NaN, quietened), and a zero
///   result takes the most negative (`Min`) or most positive (`Max`) sign of the two zero
///   operands.
/// * `MinNum`/`MaxNum` are the **numeric** forms (FMINNM/FMAXNM): a single quiet NaN
///   operand is replaced by the operation's identity value (+inf for `MinNum`, -inf for
///   `MaxNum`) before the comparison, so a lone quiet NaN loses to any number; a signalling
///   NaN is still propagated.
/// * `Add`, `Sub`, `Mul` and `Div` follow IEEE-754: the sign of a zero result is the IEEE
///   one, `x/0` is an infinity with the exclusive-or sign and `0/0` is the default NaN.
/// * `Sub` is `lhs - rhs`; the operand order is never commuted, because NaN payload
///   propagation is defined by it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpBinaryOp {
    /// Addition.
    Add,
    /// Subtraction: `lhs - rhs`.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// NaN-propagating minimum (A64 `FMIN`).
    Min,
    /// NaN-propagating maximum (A64 `FMAX`).
    Max,
    /// Numeric minimum (A64 `FMINNM`).
    MinNum,
    /// Numeric maximum (A64 `FMAXNM`).
    MaxNum,
    /// Multiply, but an exact zero times an infinity is a signed 2.0 instead of a NaN (A64
    /// `FMULX`).
    ///
    /// FMULX is FMUL in every other respect, including the NaN propagation order: the special
    /// case applies only to the `0 * inf` and `inf * 0` lane combinations, which FMUL turns into
    /// the default NaN and FMULX into `+2.0` or `-2.0` from the exclusive-or of the operand
    /// signs.
    MulX,
}

impl FpBinaryOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            FpBinaryOp::Add => "fadd",
            FpBinaryOp::Sub => "fsub",
            FpBinaryOp::Mul => "fmul",
            FpBinaryOp::Div => "fdiv",
            FpBinaryOp::Min => "fmin",
            FpBinaryOp::Max => "fmax",
            FpBinaryOp::MinNum => "fminnm",
            FpBinaryOp::MaxNum => "fmaxnm",
            FpBinaryOp::MulX => "fmulx",
        }
    }

    /// Whether the operation has a defined packed [Type::V128_F16] form.
    ///
    /// `Add`, `Sub`, `Mul` and `Div` are the four binary operations whose exact result rounded
    /// once to binary16 equals the binary32 evaluation rounded again: a binary32 result carries
    /// 24 significand bits, which is at least the `2 * 11 + 2` a single binary16 rounding
    /// needs. `MulX` is excluded because its zero-times-infinity special case belongs to the
    /// half format, and the min/max forms are excluded from the packed form because a packed
    /// lowering would have to reproduce their NaN and zero-sign selection in every lane. A
    /// fused multiply-add is excluded for a different reason: one rounding of the whole
    /// expression is not two roundings through binary32 (see [FpFmaOp]).
    pub const fn supports_half(self) -> bool {
        matches!(
            self,
            FpBinaryOp::Add | FpBinaryOp::Sub | FpBinaryOp::Mul | FpBinaryOp::Div
        )
    }

    /// Whether the operation has a defined scalar [Type::F16] form.
    ///
    /// This is [FpBinaryOp::supports_half] plus the min/max family. `FMIN`/`FMAX` and their
    /// numeric variants are **not** an arithmetic operation in the half format: their NaN
    /// propagation order and their signed-zero selection are defined on the 16-bit encodings,
    /// so a binary32 evaluation would lose the rule even though the numeric order survives the
    /// exact promotion. The scalar IR form names that half-encoding semantics, and the backend
    /// implements it without rounding the min/max decision through another format.
    ///
    /// The packed forms stay restricted to [FpBinaryOp::supports_half]; the lifter decomposes a
    /// packed min/max into one scalar operation per lane.
    pub const fn supports_half_scalar(self) -> bool {
        self.supports_half() || self.is_minmax()
    }

    /// Whether the operation is one of the min/max forms.
    pub const fn is_minmax(self) -> bool {
        matches!(
            self,
            FpBinaryOp::Min | FpBinaryOp::Max | FpBinaryOp::MinNum | FpBinaryOp::MaxNum
        )
    }
}

/// A fused multiply-add variation, parameterised exactly like AArch64's `FPMulAdd`:
///
/// `text
/// result = (negates_product ? -a : a) * b + (negates_addend ? -c : c)
/// `
///
/// with **one** rounding of the whole expression: the product is not rounded before the add. The
/// negation is applied to the operand before it enters the fused operation, which is what makes
/// the NaN propagation order match the architecture: the multiplicand `a` is considered first,
/// then `b`, then the addend `c`, with signalling NaNs taking precedence over quiet ones.
///
/// The A64 encodings map onto the four variants as:
///
/// | A64 | variant |
/// |---|---|
/// | `FMADD` | [FpFmaOp::Madd] |
/// | `FMSUB` | [FpFmaOp::Msub] |
/// | `FNMADD` | [FpFmaOp::Nmadd] |
/// | `FNMSUB` | [FpFmaOp::Nmsub] |
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpFmaOp {
    /// `a * b + c` (A64 `FMADD`).
    Madd,
    /// `(-a) * b + c` (A64 `FMSUB`).
    Msub,
    /// `a * b + (-c)` (A64 `FNMADD`).
    Nmadd,
    /// `(-a) * b + (-c)` (A64 `FNMSUB`).
    Nmsub,
}

impl FpFmaOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            FpFmaOp::Madd => "fmadd",
            FpFmaOp::Msub => "fmsub",
            FpFmaOp::Nmadd => "fnmadd",
            FpFmaOp::Nmsub => "fnmsub",
        }
    }

    /// Whether the multiplicand is negated before the fused operation.
    pub const fn negates_product(self) -> bool {
        matches!(self, FpFmaOp::Msub | FpFmaOp::Nmsub)
    }

    /// Whether the addend is negated before the fused operation.
    pub const fn negates_addend(self) -> bool {
        matches!(self, FpFmaOp::Nmadd | FpFmaOp::Nmsub)
    }
}

/// A scalar floating-point comparison predicate, producing `i1`.
///
/// The predicate names the *ordered* relations plus the two unordered predicates: a comparison
/// involving a NaN is unordered, so every ordered predicate is false, `Ord` is false and
/// `Unord` is true. `-0.0` and `+0.0` compare equal.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpCmpPred {
    /// Equal.
    Eq,
    /// Not equal (true when unordered).
    Ne,
    /// Less than.
    Lt,
    /// Less than or equal.
    Le,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    Ge,
    /// Ordered: neither operand is a NaN.
    Ord,
    /// Unordered: at least one operand is a NaN.
    Unord,
}

impl FpCmpPred {
    /// Mnemonic suffix.
    pub const fn name(self) -> &'static str {
        match self {
            FpCmpPred::Eq => "eq",
            FpCmpPred::Ne => "ne",
            FpCmpPred::Lt => "lt",
            FpCmpPred::Le => "le",
            FpCmpPred::Gt => "gt",
            FpCmpPred::Ge => "ge",
            FpCmpPred::Ord => "ord",
            FpCmpPred::Unord => "unord",
        }
    }

    /// Whether the predicate is true when the operands are unordered.
    pub const fn is_true_when_unordered(self) -> bool {
        matches!(self, FpCmpPred::Ne | FpCmpPred::Unord)
    }
}

/// A scalar floating-point conversion, named by its A64 encoding rather than by its type pair:
/// the operand and result types already say what the conversion does.
///
/// | variant | source | result | A64 |
/// |---|---|---|---|
/// | [FpConvertOp::SCvtf] | `i32`/`i64` | `f32`/`f64` | `SCVTF` |
/// | [FpConvertOp::UCvtf] | `i32`/`i64` | `f32`/`f64` | `UCVTF` |
/// | [FpConvertOp::FCvtzs] | `f32`/`f64` | `i32`/`i64` | `FCVTZS` |
/// | [FpConvertOp::FCvtzu] | `f32`/`f64` | `i32`/`i64` | `FCVTZU` |
/// | [FpConvertOp::Widen] | `f32` | `f64` | `FCVT d, s` |
/// | [FpConvertOp::Narrow] | `f64` | `f32` | `FCVT s, d` |
/// | [FpConvertOp::NarrowOdd] | `f64` | `f32` | `FCVTXN` |
/// | [FpConvertOp::WidenHalf] | `f16` | `f32` | `FCVT s, h` |
/// | [FpConvertOp::NarrowHalf] | `f32` | `f16` | `FCVT h, s` |
/// | [FpConvertOp::WidenBf16] | `bf16` | `f32` | (exact widening) |
/// | [FpConvertOp::NarrowBf16] | `f32` | `bf16` | `BFCVT`/`BFCVTN` |
///
/// The BFloat16 pair is not an ordinary IEEE conversion chain: `NarrowBf16` rounds to
/// nearest even regardless of the FP rounding mode and `WidenBf16` is an exact bit shift.
/// No other operation accepts a `bf16` operand.
///
/// `f16` <-> `f64` is not a conversion of its own: the half format widens exactly through
/// `f32` ([FpConvertOp::WidenHalf] then [FpConvertOp::Widen]), and narrows through
/// [FpConvertOp::NarrowHalf] then [FpConvertOp::NarrowOdd] reversed, i.e. a binary64 ->
/// binary32 round-to-odd intermediate followed by [FpConvertOp::NarrowHalf]. That pair is
/// exactly the correctly rounded binary64 -> binary16 conversion, because the round-to-odd
/// intermediate carries the sticky information the second rounding needs.
///
/// Integer-to-float conversions are correctly rounded under the default environment.
/// Float-to-integer conversions round **toward zero** and **saturate** exactly as AArch64
/// specifies: a NaN converts to zero and a value beyond the destination range saturates to the
/// destination's minimum or maximum (an unsigned destination cannot go below zero). The
/// destination width is the result type's width, so a 32-bit conversion saturates at
/// `i32::MIN`/`i32::MAX` (`u32::MAX`) even when the operand is a binary64 value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FpConvertOp {
    /// Signed integer to floating point.
    SCvtf,
    /// Unsigned integer to floating point.
    UCvtf,
    /// Floating point to signed integer, round toward zero, saturating.
    FCvtzs,
    /// Floating point to unsigned integer, round toward zero, saturating.
    FCvtzu,
    /// binary32 to binary64.
    Widen,
    /// binary64 to binary32.
    Narrow,
    /// binary64 to binary32 with round-to-odd (A64 `FCVTXN`).
    ///
    /// The result is the correctly rounded binary32 value except that an inexact result has
    /// its least significant fraction bit forced to one, which is exactly the round-to-odd rule
    /// that makes two successive narrowing conversions equal a single correctly rounded one. An
    /// exact result, an infinity and a NaN keep the ordinary narrowing result.
    NarrowOdd,
    /// binary16 to binary32 (A64 `FCVT Sd, Hn`).
    ///
    /// Exact: every binary16 value is a binary32 value with the same exponent range and fewer
    /// significand bits, so the widening never rounds and never changes a finite value. A NaN
    /// keeps its sign, takes the quiet bit and its payload moves into the high fraction bits.
    WidenHalf,
    /// binary32 to binary16 (A64 `FCVT Hd, Sn`).
    ///
    /// Correctly rounded (round to nearest, ties to even) with the binary16 subnormal range and
    /// overflow to infinity. A NaN keeps its sign, takes the quiet bit and the high payload
    /// bits, exactly the architecture's conversion.
    NarrowHalf,
    /// binary32 to BFloat16 (A64 `BFCVT`, `BFCVTN`, `BFCVTN2`).
    ///
    /// Round to nearest, ties to even, **independent of the FP rounding mode** (the
    /// architecture defines BFCVT as always RNE), with the BFloat16 subnormal range and
    /// overflow to infinity. A NaN keeps its sign, takes the quiet bit and the high seven
    /// payload bits. BFloat16 shares binary32's exponent range and bias, so the result is the
    /// high 16 bits of a correctly rounded binary32 significand.
    NarrowBf16,
    /// BFloat16 to binary32.
    ///
    /// Exact: every BFloat16 value is a binary32 value with the same exponent range and a
    /// seven-bit fraction, so the widening is a shift of the encoding into the high half and
    /// never rounds. There is no A64 instruction for this direction; the IR names it because
    /// the dot-product forms consume their BFloat16 lanes exactly this way.
    WidenBf16,
}

impl FpConvertOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            FpConvertOp::SCvtf => "scvtf",
            FpConvertOp::UCvtf => "ucvtf",
            FpConvertOp::FCvtzs => "fcvtzs",
            FpConvertOp::FCvtzu => "fcvtzu",
            FpConvertOp::Widen => "fcvt-widen",
            FpConvertOp::Narrow => "fcvt-narrow",
            FpConvertOp::NarrowOdd => "fcvtxn",
            FpConvertOp::WidenHalf => "fcvt-half-widen",
            FpConvertOp::NarrowHalf => "fcvt-half-narrow",
            FpConvertOp::NarrowBf16 => "bfcvt",
            FpConvertOp::WidenBf16 => "bfcvt-widen",
        }
    }
}

/// The operation producing an `nzcv` value from an integer addition or subtraction.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FlagBinOp {
    /// Add with carry semantics (carry out is x86 CF).
    Add,
    /// Subtract with borrow semantics (carry out is `!CF`).
    Sub,
}

impl FlagBinOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            FlagBinOp::Add => "adds",
            FlagBinOp::Sub => "subs",
        }
    }

    /// The `FlagKind` a producer of this op must carry.
    pub const fn flag_kind(self) -> FlagKind {
        match self {
            FlagBinOp::Add => FlagKind::Add,
            FlagBinOp::Sub => FlagKind::Sub,
        }
    }
}

/// One flag of the NZCV tuple.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum FlagField {
    /// Negative.
    N,
    /// Zero.
    Z,
    /// Carry.
    C,
    /// Overflow.
    V,
}

impl FlagField {
    /// Single-letter name.
    pub const fn name(self) -> &'static str {
        match self {
            FlagField::N => "n",
            FlagField::Z => "z",
            FlagField::C => "c",
            FlagField::V => "v",
        }
    }
}

/// An instruction kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum InstKind {
    /// A constant. The result type selects the payload interpretation.
    Constant(Constant),
    /// Integer binary operation; result and both operands have the same integer type.
    Binary {
        /// Operation.
        op: BinOp,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Integer unary operation.
    Unary {
        /// Operation.
        op: UnaryOp,
        /// Operand.
        operand: ValueId,
    },
    /// Integer shift. Value and amount have the same integer type.
    Shift {
        /// Operation.
        op: ShiftOp,
        /// Shifted value.
        value: ValueId,
        /// Shift amount.
        amount: ValueId,
    },
    /// Integer rotate. Value and amount have the same integer type.
    Rotate {
        /// Operation.
        op: RotateOp,
        /// Rotated value.
        value: ValueId,
        /// Rotate amount.
        amount: ValueId,
    },
    /// Byte reversal within fixed-size groups.
    ///
    /// The value is split into `group`-byte chunks across the integer's type width; the byte order
    /// inside every chunk is reversed and the chunk order is preserved. This is exactly A64
    /// REV16 (`group = 2`), REV32 (`group = 4`) and REV64 (`group = 8`). `group` must be 2, 4 or
    /// 8 and the type width must be a whole multiple of `group * 8` bits.
    ReverseBytes {
        /// Value to reverse.
        value: ValueId,
        /// Reversal group size in bytes (2, 4 or 8).
        group: u8,
    },
    /// Integer comparison; result is `i1`.
    Compare {
        /// Predicate.
        pred: CmpPred,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Conditional select; `then` and `else` have the result type.
    Select {
        /// `i1` condition; true selects `then_value`.
        cond: ValueId,
        /// Value when the condition is true.
        then_value: ValueId,
        /// Value when the condition is false.
        else_value: ValueId,
    },
    /// Width-changing integer conversion.
    Cast {
        /// Conversion.
        op: CastOp,
        /// Source value.
        value: ValueId,
    },
    /// Bit-preserving reinterpretation between integer or vector types of equal width.
    Bitcast {
        /// Source value.
        value: ValueId,
    },
    /// Guest-memory load.
    Load {
        /// 64-bit guest address.
        addr: ValueId,
        /// Access attributes including the recovery map.
        mem: MemAttrs,
    },
    /// Guest-memory store.
    Store {
        /// 64-bit guest address.
        addr: ValueId,
        /// Stored value.
        value: ValueId,
        /// Access attributes including the recovery map.
        mem: MemAttrs,
    },
    /// Read a guest-state location.
    GetState {
        /// Location.
        key: StateKey,
    },
    /// Write a guest-state location.
    SetState {
        /// Location.
        key: StateKey,
        /// Value written.
        value: ValueId,
    },
    /// Materialise NZCV from an integer add/sub, optionally with a carry input (`i1`).
    NzcvFromBin {
        /// Carry polarity of the result.
        kind: FlagKind,
        /// Add or subtract.
        op: FlagBinOp,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
        /// Optional architectural carry input C (add polarity). For `Sub`, C=0 means a borrow.
        carry_in: Option<ValueId>,
    },
    /// Materialise NZCV from a logical result: N/Z from the value, C=V=0.
    NzcvFromLogic {
        /// The logical result.
        value: ValueId,
    },
    /// Extract one flag from an `nzcv` value as `i1`.
    NzcvTest {
        /// Flag tuple.
        nzcv: ValueId,
        /// Flag to extract.
        field: FlagField,
    },
    /// Evaluate an AArch64 condition from an `nzcv` value; result is `i1`.
    Cond {
        /// Flag tuple.
        nzcv: ValueId,
        /// Condition code.
        cond: CondCode,
    },
    /// Scalar floating-point unary operation.
    ///
    /// The operand and the result have the same floating-point type ([Type::F16], [Type::F32]
    /// or [Type::F64]); the semantics are those of [FpUnaryOp] under the AArch64 default FP
    /// environment. Binary16 exists only for the operations [FpUnaryOp::supports_half] names.
    FpUnary {
        /// Operation.
        op: FpUnaryOp,
        /// Operand.
        value: ValueId,
    },
    /// Scalar floating-point binary operation.
    ///
    /// Both operands and the result have the same floating-point type; the semantics are those
    /// of [FpBinaryOp], including the AArch64 NaN and zero-sign rules of the min/max forms.
    /// Binary16 exists only for the operations [FpBinaryOp::supports_half] names, which are
    /// exactly the ones whose binary32 evaluation rounds once to the same binary16 value.
    FpBinary {
        /// Operation.
        op: FpBinaryOp,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Scalar fused multiply-add: one rounding of `a * b + c` with the operand negations of
    /// [FpFmaOp]. The operands and result are [Type::F32] or [Type::F64] only: a fused
    /// binary16 operation needs one rounding at binary16 precision, which no binary32
    /// evaluation can reproduce.
    FpFma {
        /// Operation, including which operands are negated.
        op: FpFmaOp,
        /// Multiplicand (A64 `Vn`).
        a: ValueId,
        /// Multiplier (A64 `Vm`).
        b: ValueId,
        /// Addend (A64 `Va`).
        c: ValueId,
    },
    /// Scalar floating-point comparison producing `i1`.
    ///
    /// `signal` selects the A64 signalling form (`FCMPE`, invalid-operation on any NaN) over
    /// the quiet form (`FCMP`, invalid-operation only on a signalling NaN). The predicate
    /// result is the same for both; the flag applies to the guest's FPSR, which the IR carries
    /// as [StateKey::Fpsr] but does not update implicitly.
    FpCmp {
        /// Comparison predicate.
        pred: FpCmpPred,
        /// `true` for the signalling form (`FCMPE`).
        signal: bool,
        /// Left operand.
        lhs: ValueId,
        /// Right operand.
        rhs: ValueId,
    },
    /// Scalar floating-point conversion; the operand and result types select the direction, and
    /// [FpConvertOp] names the architectural instruction and its rounding/saturation rules.
    FpConvert {
        /// Conversion.
        op: FpConvertOp,
        /// Source value.
        value: ValueId,
    },
    /// Packed floating-point unary operation over the low `lanes` lanes of a 128-bit container.
    ///
    /// The operand and the result are the same floating-point vector type ([Type::V128_F16],
    /// [Type::V128_F32] or [Type::V128_F64]), and every lane follows the [FpUnaryOp] semantics
    /// of the scalar form under the AArch64 default FP environment. `lanes` is the number of
    /// lanes the A64 instruction names (`4H`, `8H`, `2S`, `4S` or `2D`) and is validated
    /// against the container type by [Type::accepts_fp_lanes]; the lanes above it are written
    /// as **zero**, which is the A64 `Q = 0` write rule for the 64-bit forms. An `f16`
    /// container only accepts the operations [FpUnaryOp::supports_half] names.
    FpVectorUnary {
        /// Operation.
        op: FpUnaryOp,
        /// Number of active lanes (2 or 4 for `f32`, 2 for `f64`).
        lanes: u8,
        /// Operand container.
        value: ValueId,
    },
    /// Packed floating-point binary operation over the low `lanes` lanes.
    ///
    /// Both operands and the result are the same floating-point vector type; the lane semantics
    /// are exactly those of [FpBinaryOp], including the AArch64 NaN propagation order and the
    /// min/max zero-sign rules. Lanes above `lanes` are written as zero. An `f16` container
    /// only accepts the operations [FpBinaryOp::supports_half] names.
    FpVectorBinary {
        /// Operation.
        op: FpBinaryOp,
        /// Number of active lanes.
        lanes: u8,
        /// Left (A64 `Vn`) container.
        lhs: ValueId,
        /// Right (A64 `Vm`) container.
        rhs: ValueId,
    },
    /// Packed fused multiply-add: one rounding of `a * b + c` in every active lane, with the
    /// operand negations of [FpFmaOp].
    ///
    /// The three operands and the result are the same floating-point vector type ([Type::V128_F32]
    /// or [Type::V128_F64] only: a packed binary16 fused form would double-round). This is the
    /// A64 `FMLA`/`FMLS` family (which the architecture defines as fused) as well as any
    /// other packed fused form. Lanes above `lanes` are written as zero.
    FpVectorFma {
        /// Operation, including which operands are negated.
        op: FpFmaOp,
        /// Number of active lanes.
        lanes: u8,
        /// Multiplicand (A64 `Vn`).
        a: ValueId,
        /// Multiplier (A64 `Vm`).
        b: ValueId,
        /// Addend (A64 `Vd`).
        c: ValueId,
    },
    /// Packed floating-point compare producing an integer vector of all-ones/all-zeros lanes.
    ///
    /// The operands are a floating-point vector type ([Type::V128_F32] or [Type::V128_F64];
    /// there is no binary16 compare form in the IR) and the result is its integer sibling
    /// ([Type::fp_cmp_result]: `v128<4xi32>` for `f32` lanes, `v128<2xi64>` for `f64`
    /// lanes), because the architectural result is a bit pattern, not a number. `lanes` is the
    /// number of compared lanes and the lanes above it are zero, so the result is a mask in
    /// exactly the shape the A64 `FCMEQ`/`FCMGT`/`FCMGE`/`FACGE`/`FACGT` family
    /// produces. `absolute` compares the magnitudes (sign bits cleared, the `FAC*` forms).
    /// The predicate is the [FpCmpPred] relation of the scalar compare: a comparison with a NaN
    /// operand is unordered, an ordered predicate is then false, and `Ne`/`Unord` are true.
    FpVectorCmp {
        /// Comparison predicate.
        pred: FpCmpPred,
        /// Compare the magnitudes instead of the signed values (A64 `FACGE`/`FACGT`).
        absolute: bool,
        /// Number of active lanes.
        lanes: u8,
        /// Left (A64 `Vn`) container.
        lhs: ValueId,
        /// Right (A64 `Vm`) container.
        rhs: ValueId,
    },
    /// Packed floating-point conversion between floating-point and integer vector types.
    ///
    /// [FpConvertOp] names the conversion and its rounding/saturation rules exactly as the
    /// scalar form does; the operand and result are the corresponding 128-bit vector types
    /// (`v128<4xf32>` <-> `v128<4xi32>`, `v128<2xf64>` <-> `v128<2xi64>`, the
    /// `Widen`/`Narrow` pair between `f32` and `f64`, and the `WidenHalf`/`NarrowHalf` pair
    /// between `v128<8xf16>` and `v128<4xf32>`). `lanes` is the number
    /// of active lanes of the **floating-point** side (the integer side has the same count, and
    /// a widening or narrowing conversion has the same count on both sides); lanes above it are
    /// written as zero.
    FpVectorConvert {
        /// Conversion.
        op: FpConvertOp,
        /// Number of active lanes.
        lanes: u8,
        /// Source container.
        value: ValueId,
    },
    /// Packed fixed-point conversion (`SCVTF`/`UCVTF`/`FCVTZS`/`FCVTZU` with a `#fbits`
    /// scale).
    ///
    /// The operand and result types are the same pair as the unscaled
    /// [InstKind::FpVectorConvert] form (`v128<4xi32>` <-> `v128<4xf32>`, `v128<2xi64>` <->
    /// `v128<2xf64>`), and `fbits` is the number of fractional bits: the integer side is
    /// scaled by `2^-fbits` on the way to floating point and by `2^fbits` on the way back.
    /// Lanes above the active count are written as zero.
    FpVectorFixedConvert {
        /// Conversion direction (only the integer <-> floating-point variants are valid).
        op: FpConvertOp,
        /// Number of fractional bits (1..=64).
        fbits: u8,
        /// Number of active lanes.
        lanes: u8,
        /// Source container.
        value: ValueId,
    },
    /// Materialises an `nzcv` value from four `i1` flags.
    ///
    /// This is the general flag-assembly form: `n`, `z`, `c` and `v` each contribute one
    /// bit. It exists because the A64 FP compares (`FCMP`/`FCMPE`) produce a flag image that
    /// no integer add, subtract or logical operation can reproduce; the lifter assembles it from
    /// one [InstKind::FpCmp] per flag. The result has type `nzcv<unknown>`, because the flag
    /// image says nothing about a carry polarity.
    NzcvFromBits {
        /// Negative flag (`i1`).
        n: ValueId,
        /// Zero flag (`i1`).
        z: ValueId,
        /// Carry flag (`i1`).
        c: ValueId,
        /// Overflow flag (`i1`).
        v: ValueId,
    },
    /// Lane-wise integer vector binary operation over the 128-bit V-register container.
    ///
    /// Both operands and the result are [`Type::I128`]. `Add`/`Sub`/`Mul` wrap within each lane
    /// of `lane` bits and are applied to every lane independently; `And`/`Orr`/`Eor` are bitwise
    /// over the whole container and ignore `lane`. A `Mul` lane must be 8, 16 or 32 bits wide,
    /// because A64 encodes no 64-bit lane vector multiply.
    ///
    /// `q` is the A64 `Q` bit, not a convenience flag: a `Q = 0` instruction operates on the low
    /// 64 bits only **and must zero the high 64 bits of the destination**, because the
    /// architectural V register is 128 bits wide. The IR therefore states the number of live
    /// lanes as part of the operation.
    VectorBin {
        /// Operation.
        op: VectorBinOp,
        /// Lane width (meaningful for the lane-wise operations).
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Left (A64 `Vn`) operand.
        lhs: ValueId,
        /// Right (A64 `Vm`) operand.
        rhs: ValueId,
    },
    /// Reduce every live lane of one container to one scalar lane (A64 `ADDV`, `SMAXV`,
    /// `UMAXV`, `SMINV`, `UMINV`).
    ///
    /// The result is exactly one lane wide: its type is [crate::ir::VectorLane::int_type] for
    /// `lane`, and the architectural V-register write is that value zero-extended to 128 bits
    /// (a separate [`InstKind::Cast`] with `Zext`). `q` has the same meaning as in
    /// [`InstKind::VectorBin`]: `false` reduces the low 64 bits of the container only. See
    /// [VectorReduceOp] for the lane restrictions.
    VectorReduce {
        /// Reduction operation.
        op: VectorReduceOp,
        /// Lane width of the source container and of the result.
        lane: VectorLane,
        /// A64 `Q` bit: `false` reduces the low 64 bits only.
        q: bool,
        /// Source container.
        value: ValueId,
    },
    /// Pairwise (horizontal) operation over adjacent lanes of two containers (A64 `ADDP`,
    /// `UMAXP`, `UMINP`, `SMAXP`, `SMINP`).
    ///
    /// The low half of the result is `op` over adjacent lane pairs of `lhs` and the high half is
    /// `op` over adjacent lane pairs of `rhs`; see [VectorPairwiseOp] for the exact pairing.
    /// `q` has the same meaning as in [`InstKind::VectorBin`]: `false` restricts both sources to
    /// their low 64 bits and zeroes the high 64 bits of the result.
    VectorPairwise {
        /// Pairwise operation.
        op: VectorPairwiseOp,
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// First source container (A64 `Vn`).
        lhs: ValueId,
        /// Second source container (A64 `Vm`).
        rhs: ValueId,
    },
    /// Broadcast a scalar into every lane; result is [`Type::I128`] (A64 `DUP (general)`).
    ///
    /// The operand's type is exactly the lane's integer type ([crate::ir::VectorLane::int_type])
    /// and carries the low lane-width bits of the source GPR. `q` has the same meaning as in
    /// [`InstKind::VectorBin`].
    VectorDup {
        /// Lane width and therefore the operand type.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Scalar source.
        value: ValueId,
    },
    /// Compare every lane against zero, yielding all-ones or all-zero lanes; result is
    /// [`Type::I128`] (A64 `CMEQ`/`CMGT`/`CMGE`/`CMLE`/`CMLT` `#0`).
    ///
    /// The comparison is signed for the ordered predicates ([`CmpPred::Sgt`] etc.) and unsigned
    /// for the unsigned ones; both are exact against the constant zero, so `Ugt` is "not equal",
    /// `Uge` is all ones and `Ult` is all zeros. `q` has the same meaning as in
    /// [`InstKind::VectorBin`].
    VectorCmpZero {
        /// Comparison predicate.
        pred: CmpPred,
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Container to compare.
        value: ValueId,
    },
    /// Lane-wise compare of two containers, yielding all-ones or all-zero lanes
    ///
    /// This is the register form of [`InstKind::VectorCmpZero`] (A64 `CMEQ`/`CMGT`/`CMGE`/
    /// `CMHI`/`CMHS`, and the `CMLE`/`CMLT` aliases, which swap the operands of the greater
    /// forms). Every lane of `lhs` is compared with the same lane of `rhs` under [`CmpPred`];
    /// the result lane is all ones when the predicate holds and all zeros otherwise. `q` has
    /// the same meaning as in [`InstKind::VectorBin`].
    VectorCmp {
        /// Comparison predicate.
        pred: CmpPred,
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Left (A64 `Vn`) operand.
        lhs: ValueId,
        /// Right (A64 `Vm`) operand.
        rhs: ValueId,
    },
    /// Byte-granular table lookup over one to four consecutive containers (A64 `TBL`/`TBX`).
    ///
    /// Every byte of `index` selects a byte of the table formed by concatenating
    /// `table[0] .. table[count - 1]`: an index below `count * 16` selects byte `index & 15` of
    /// table register `index >> 4`. An out-of-range index yields zero for `TBL` and keeps the
    /// corresponding byte of `merge` (the architectural `Vd`) for `TBX`, which is why `merge` is
    /// `Some` exactly when the operation is `TBX`.
    ///
    /// `count` is 1..=4 and `table[i]` is `Some` exactly for `i < count`. `q = false` inspects
    /// the low eight index bytes and zeroes the high 64 bits of the result.
    VectorTable {
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Register count (1..=4).
        count: u8,
        /// Table registers; only the first `count` entries are used.
        table: [Option<ValueId>; 4],
        /// Byte indices (A64 `Vm`).
        index: ValueId,
        /// Table base for `TBX` (the destination `Vd`); `None` for `TBL`.
        merge: Option<ValueId>,
    },
    /// Extract one lane as a scalar integer (A64 `UMOV`/`SMOV`).
    ///
    /// The result type is exactly the lane's integer type ([crate::ir::VectorLane::int_type]) and
    /// carries the lane's bits zero-extended. `SMOV`'s sign extension is a separate [InstKind::Cast],
    /// which keeps the extract itself independent of the destination GPR width.
    VectorLaneExtract {
        /// Lane width.
        lane: VectorLane,
        /// Lane index within the 128-bit container.
        index: u8,
        /// Source container.
        value: ValueId,
    },
    /// Insert one scalar integer into a lane (A64 `INS (general)`/`INS (element)`).
    ///
    /// `value` has exactly the lane's integer type, and only its low lane-width bits are used.
    /// With `q = false` the destination container is 64 bits wide and the high 64 bits of the
    /// result are zero.
    VectorLaneInsert {
        /// Lane width.
        lane: VectorLane,
        /// Lane index within the 128-bit container.
        index: u8,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Destination container whose other lanes are preserved.
        vector: ValueId,
        /// Scalar value inserted.
        value: ValueId,
    },
    /// Byte-granular alignment of two containers (A64 `EXT`).
    ///
    /// The result is `(rhs:lhs) >> (imm * 8)` truncated to 128 bits: `rhs` supplies the bytes
    /// above `lhs`. With `q = false` only the low 64 bits of each source take part and the high
    /// 64 bits of the result are zero.
    VectorExt {
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Byte offset within the 32-byte concatenation (0..=15).
        imm: u8,
        /// Low source container (A64 `Vn`).
        lhs: ValueId,
        /// High source container (A64 `Vm`).
        rhs: ValueId,
    },
    /// Whole-container lane permutation (A64 `ZIP`/`UZP`/`TRN`).
    ///
    /// The permutation is defined over the concatenation of the two containers at the operation's
    /// lane width; `q = false` restricts the sources and destination to the low 64 bits.
    VectorPermute {
        /// Permutation.
        op: VectorPermuteOp,
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// First source container (A64 `Vn`).
        lhs: ValueId,
        /// Second source container (A64 `Vm`).
        rhs: ValueId,
    },
    /// Shift every lane of a container by an immediate (A64 `SHL`/`USHR`/`SSHR`/`SRI`).
    ///
    /// `Sri` keeps the destination container's `amount` high bits of every lane and inserts the
    /// logically shifted source below them, so it names the destination in `insert`; every other
    /// operation sets `insert` to `None`.
    VectorShiftImm {
        /// Shift operation.
        op: VectorShiftOp,
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// Source container (A64 `Vn`).
        value: ValueId,
        /// Destination container for `Sri`; `None` otherwise.
        insert: Option<ValueId>,
        /// Shift amount in bits, at most the lane width.
        amount: u8,
    },
    /// Widening shift left of every lane (A64 `SHLL`/`SSHLL`/`USHLL` and the `2` forms).
    ///
    /// The selected 64 bits of the source (low half for `high = false`, high half for `high =
    /// true`, which is the A64 `Q` bit) hold `64 / lane.bits()` lanes. Every lane is sign- or
    /// zero-extended to twice its width and shifted left by `amount`, which is at most the source
    /// lane width (`SHLL` shifts by exactly that, the widening shifts by less). The result always
    /// fills the whole 128-bit container; the `Q` bit selects the source half, never a 64-bit
    /// destination.
    VectorShiftLong {
        /// Source lane width; the result lanes are twice as wide.
        lane: VectorLane,
        /// A64 `Q` bit: use the high 64 bits of the source.
        high: bool,
        /// Signed (`SSHLL`) or unsigned (`USHLL`/`SHLL`) source extension.
        signed: bool,
        /// Shift amount in bits, at most the source lane width.
        amount: u8,
        /// Source container.
        value: ValueId,
    },
    /// Per-lane shift by a register amount (A64 `SSHL`/`USHL`).
    ///
    /// The amount of a lane is the low **byte** of the same lane of `amount`, interpreted as a
    /// signed 8-bit integer. A non-negative amount shifts the lane left by that many bits (zero
    /// when it is at least the lane width). A negative amount shifts it right by the magnitude,
    /// logically for `USHL` and arithmetically (sign fill) for `SSHL`; magnitudes at or above
    /// the lane width saturate to zero (`USHL`) or the sign fill (`SSHL`). `q` has the same
    /// meaning as in [`InstKind::VectorBin`].
    VectorShiftReg {
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// `true` for `SSHL` (arithmetic right shift), `false` for `USHL`.
        signed: bool,
        /// Shifted container (A64 `Vn`).
        value: ValueId,
        /// Per-lane shift amounts (A64 `Vm`).
        amount: ValueId,
    },
    /// Lane-wise wrapping multiply and accumulate (A64 `MLA`/`MLS`).
    ///
    /// Every lane computes `addend ± lhs * rhs` with two's-complement wrapping within the lane.
    /// `subtract` selects `MLS`.
    VectorMulAdd {
        /// Lane width.
        lane: VectorLane,
        /// A64 `Q` bit: `false` means the low 64 bits only, high 64 bits zero.
        q: bool,
        /// `true` for `MLS` (subtract the product), `false` for `MLA`.
        subtract: bool,
        /// Accumulator container (A64 `Vd`).
        addend: ValueId,
        /// Multiplicand (A64 `Vn`).
        lhs: ValueId,
        /// Multiplier (A64 `Vm`).
        rhs: ValueId,
    },
    /// Widening lane-wise multiply, low or high half (A64 `SMULL`/`SMULL2`/`UMULL`/`UMULL2`).
    ///
    /// Every lane of the two source containers is doubled in width and multiplied exactly, so
    /// the result is always a full 128-bit container of `2 * lane.bits()` lanes. `high` is the
    /// A64 `Q` bit: it selects the *high 64 bits of the sources* (`SMULL2`) rather than a
    /// 64-bit result, so the result is never truncated and the high 64 bits are always written.
    /// `signed` selects `SMULL` over `UMULL`. There is deliberately no accumulate form.
    VectorMulLong {
        /// Source lane width; the result lanes are twice as wide.
        lane: VectorLane,
        /// A64 `Q` bit: use the high 64 bits of both sources.
        high: bool,
        /// Signed (`SMULL`) or unsigned (`UMULL`) sources.
        signed: bool,
        /// Multiplicand (A64 `Vn`).
        lhs: ValueId,
        /// Multiplier (A64 `Vm`).
        rhs: ValueId,
    },
    /// Atomic read-modify-write over guest memory (A64 FEAT_LSE and CAS/CASP).
    ///
    /// The access width is `mem.size` (1, 2, 4 or 8 bytes), except for `Casp`, whose two
    /// elements are each `mem.size` bytes and are addressed consecutively. The instruction
    /// reads the old memory value, computes the new value from [AtomicRmwOp], writes the new
    /// value (including for a failed CAS, which writes the old value back exactly as the
    /// interpreter does) and produces the **old** value:
    ///
    /// * every operation except `Casp` produces an `i64` holding the old element
    ///   zero-extended to 64 bits;
    /// * `Casp` produces an `i128` whose low element is the old value at `addr` and whose
    ///   high element is the old value at `addr + mem.size`.
    ///
    /// `operand` is A64 `Rs` (the expected value for CAS/CASP) and `operand2` is A64 `Rt`
    /// (the replacement value); for a failed CAS the memory content is unchanged. For `Casp`
    /// both operands are `i128` packed pairs in the same layout as the result. Every other
    /// operation has `operand2 == None` and ignores the return value's role.
    ///
    /// The operation is atomic with respect to the **single-threaded guest model**: the IR does
    /// not promise cross-thread ordering, but a backend may use a locked instruction or a
    /// compare-exchange loop. `mem.order` records the A64 acquire/release attribute.
    AtomicRmw {
        /// Operation.
        op: AtomicRmwOp,
        /// 64-bit guest address.
        addr: ValueId,
        /// A64 `Rs` operand (expected pair for `Casp`).
        operand: ValueId,
        /// A64 `Rt` replacement value; `Some` exactly for `Cas` and `Casp`.
        operand2: Option<ValueId>,
        /// Access attributes including the recovery map; `size` is the element size.
        mem: MemAttrs,
    },
    /// Load-exclusive: reads `mem.size` bytes and arms the exclusive monitor.
    ///
    /// The result is the loaded value zero-extended to `i64`. The monitor is the same state
    /// `CpuState::exclusive_addr/value/size/valid` that the interpreter uses, so a T0-executed
    /// `STXR` after a T2 `LDXR` (and the reverse) observes exactly the same monitor.
    ExclusiveLoad {
        /// 64-bit guest address.
        addr: ValueId,
        /// Access attributes including the recovery map and acquire/release order.
        mem: MemAttrs,
    },
    /// Store-exclusive: writes `mem.size` bytes iff the exclusive monitor matches memory.
    ///
    /// The monitor records the value loaded by the most recent [`InstKind::ExclusiveLoad`].
    /// The store succeeds only if the monitor is valid, its address and width match, and the
    /// memory still holds the monitored value; the monitor is cleared in every case. The result
    /// is the `i32` status: 0 on success and 1 on failure, exactly the A64 `Ws` result. A
    /// successful store also commits `value` (its low `mem.size` bytes).
    ExclusiveStore {
        /// 64-bit guest address.
        addr: ValueId,
        /// Stored value; only the low `mem.size` bytes are used.
        value: ValueId,
        /// Access attributes including the recovery map and acquire/release order.
        mem: MemAttrs,
    },
}

/// An atomic read-modify-write operation (A64 FEAT_LSE plus CAS/CASP).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AtomicRmwOp {
    /// Add the operand (`LDADD`).
    Add,
    /// Clear the operand's bits (`LDCLR`).
    Clr,
    /// Exclusive-or the operand (`LDEOR`).
    Eor,
    /// Set the operand's bits (`LDSET`).
    Set,
    /// Signed maximum (`LDSMAX`).
    SMax,
    /// Signed minimum (`LDSMIN`).
    SMin,
    /// Unsigned maximum (`LDUMAX`).
    UMax,
    /// Unsigned minimum (`LDUMIN`).
    UMin,
    /// Swap with the operand (`SWP`).
    Swap,
    /// Compare and swap one element (`CAS`).
    Cas,
    /// Compare and swap a pair (`CASP`).
    Casp,
}

impl AtomicRmwOp {
    /// Mnemonic.
    pub const fn name(self) -> &'static str {
        match self {
            AtomicRmwOp::Add => "add",
            AtomicRmwOp::Clr => "clr",
            AtomicRmwOp::Eor => "eor",
            AtomicRmwOp::Set => "set",
            AtomicRmwOp::SMax => "smax",
            AtomicRmwOp::SMin => "smin",
            AtomicRmwOp::UMax => "umax",
            AtomicRmwOp::UMin => "umin",
            AtomicRmwOp::Swap => "swap",
            AtomicRmwOp::Cas => "cas",
            AtomicRmwOp::Casp => "casp",
        }
    }

    /// Whether this is the pair compare-and-swap.
    pub const fn is_pair(self) -> bool {
        matches!(self, AtomicRmwOp::Casp)
    }

    /// Whether this operation compares against the operand before writing.
    pub const fn is_compare_swap(self) -> bool {
        matches!(self, AtomicRmwOp::Cas | AtomicRmwOp::Casp)
    }
}

impl InstKind {
    /// Whether this kind defines a result value.
    pub const fn result_required(self) -> bool {
        !matches!(self, InstKind::Store { .. } | InstKind::SetState { .. })
    }

    /// Whether the instruction is side-effect free and safe to delete when unused.
    ///
    /// Loads are intentionally not pure: a dead load can still fault. `GetState` is pure because
    /// guest state is only observable through explicit `SetState`/exits, which the verifier and
    /// passes keep ordered.
    pub const fn is_pure(self) -> bool {
        !matches!(
            self,
            InstKind::Store { .. }
                | InstKind::SetState { .. }
                | InstKind::Load { .. }
                | InstKind::AtomicRmw { .. }
                | InstKind::ExclusiveLoad { .. }
                | InstKind::ExclusiveStore { .. }
        )
    }

    /// Whether the instruction can raise a floating-point exception (FPSR cumulative flag).
    ///
    /// Such an instruction is pure in the value sense, but a backend that accumulates the
    /// guest's FPSR flags from the host computation must not delete it when its result is
    /// unused: the Arm instruction raised its exceptions regardless. `FABS`/`FNEG` never
    /// raise anything.
    pub const fn raises_fp_exceptions(self) -> bool {
        match self {
            InstKind::FpUnary { op, .. } | InstKind::FpVectorUnary { op, .. } => {
                !matches!(op, FpUnaryOp::Abs | FpUnaryOp::Neg)
            }
            InstKind::FpBinary { .. }
            | InstKind::FpFma { .. }
            | InstKind::FpCmp { .. }
            | InstKind::FpConvert { .. }
            | InstKind::FpVectorBinary { .. }
            | InstKind::FpVectorFma { .. }
            | InstKind::FpVectorCmp { .. }
            | InstKind::FpVectorConvert { .. }
            | InstKind::FpVectorFixedConvert { .. } => true,
            _ => false,
        }
    }

    /// The memory attributes, for loads, stores, atomics and exclusives.
    pub const fn memory_attrs(self) -> Option<MemAttrs> {
        match self {
            InstKind::Load { mem, .. }
            | InstKind::Store { mem, .. }
            | InstKind::AtomicRmw { mem, .. }
            | InstKind::ExclusiveLoad { mem, .. }
            | InstKind::ExclusiveStore { mem, .. } => Some(mem),
            _ => None,
        }
    }

    /// Whether this instruction is an atomic or exclusive memory operation.
    ///
    /// Such an operation is an effect even though it produces a value, so the verifier and the
    /// test evaluator treat its result as defined only after the memory side effect runs.
    pub const fn is_atomic(self) -> bool {
        matches!(
            self,
            InstKind::AtomicRmw { .. }
                | InstKind::ExclusiveLoad { .. }
                | InstKind::ExclusiveStore { .. }
        )
    }

    /// Whether this instruction materialises flags.
    pub const fn is_nzcv_producer(self) -> bool {
        matches!(
            self,
            InstKind::NzcvFromBin { .. } | InstKind::NzcvFromLogic { .. }
        )
    }

    /// Calls `f` for every operand, in a stable order.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            InstKind::Constant(_) | InstKind::GetState { .. } => {}
            InstKind::Binary { lhs, rhs, .. }
            | InstKind::Compare { lhs, rhs, .. }
            | InstKind::NzcvFromBin { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::Unary { operand, .. }
            | InstKind::ReverseBytes { value: operand, .. }
            | InstKind::Cast { value: operand, .. }
            | InstKind::Bitcast { value: operand }
            | InstKind::SetState { value: operand, .. }
            | InstKind::NzcvFromLogic { value: operand } => f(*operand),
            InstKind::Shift { value, amount, .. } | InstKind::Rotate { value, amount, .. } => {
                f(*value);
                f(*amount);
            }
            InstKind::Select {
                cond,
                then_value,
                else_value,
            } => {
                f(*cond);
                f(*then_value);
                f(*else_value);
            }
            InstKind::Load { addr, .. } => f(*addr),
            InstKind::Store { addr, value, .. } => {
                f(*addr);
                f(*value);
            }
            InstKind::AtomicRmw {
                addr,
                operand,
                operand2,
                ..
            } => {
                f(*addr);
                f(*operand);
                if let Some(operand2) = operand2 {
                    f(*operand2);
                }
            }
            InstKind::ExclusiveLoad { addr, .. } => f(*addr),
            InstKind::ExclusiveStore { addr, value, .. } => {
                f(*addr);
                f(*value);
            }
            InstKind::FpUnary { value, .. }
            | InstKind::FpConvert { value, .. }
            | InstKind::FpVectorUnary { value, .. }
            | InstKind::FpVectorConvert { value, .. }
            | InstKind::FpVectorFixedConvert { value, .. } => f(*value),
            InstKind::FpBinary { lhs, rhs, .. }
            | InstKind::FpCmp { lhs, rhs, .. }
            | InstKind::FpVectorBinary { lhs, rhs, .. }
            | InstKind::FpVectorCmp { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::FpFma { a, b, c, .. } | InstKind::FpVectorFma { a, b, c, .. } => {
                f(*a);
                f(*b);
                f(*c);
            }
            InstKind::NzcvFromBits { n, z, c, v } => {
                f(*n);
                f(*z);
                f(*c);
                f(*v);
            }
            InstKind::NzcvTest { nzcv, .. } | InstKind::Cond { nzcv, .. } => f(*nzcv),
            InstKind::VectorBin { lhs, rhs, .. } | InstKind::VectorPairwise { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::VectorDup { value, .. }
            | InstKind::VectorCmpZero { value, .. }
            | InstKind::VectorReduce { value, .. } => f(*value),
            InstKind::VectorLaneExtract { value, .. } => f(*value),
            InstKind::VectorTable {
                table,
                index,
                merge,
                ..
            } => {
                for value in table.iter().flatten() {
                    f(*value);
                }
                f(*index);
                if let Some(merge) = merge {
                    f(*merge);
                }
            }
            InstKind::VectorLaneInsert { vector, value, .. } => {
                f(*vector);
                f(*value);
            }
            InstKind::VectorExt { lhs, rhs, .. }
            | InstKind::VectorPermute { lhs, rhs, .. }
            | InstKind::VectorCmp { lhs, rhs, .. }
            | InstKind::VectorMulLong { lhs, rhs, .. } => {
                f(*lhs);
                f(*rhs);
            }
            InstKind::VectorShiftLong { value, .. } => f(*value),
            InstKind::VectorShiftReg { value, amount, .. } => {
                f(*value);
                f(*amount);
            }
            InstKind::VectorMulAdd {
                addend, lhs, rhs, ..
            } => {
                f(*addend);
                f(*lhs);
                f(*rhs);
            }
            InstKind::VectorShiftImm { value, insert, .. } => {
                f(*value);
                if let Some(insert) = insert {
                    f(*insert);
                }
            }
        }
        if let InstKind::NzcvFromBin {
            carry_in: Some(carry),
            ..
        } = self
        {
            f(*carry);
        }
    }

    /// Calls `f` for every operand, with mutable access.
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            InstKind::Constant(_) | InstKind::GetState { .. } => {}
            InstKind::Binary { lhs, rhs, .. }
            | InstKind::Compare { lhs, rhs, .. }
            | InstKind::NzcvFromBin { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            InstKind::Unary { operand, .. }
            | InstKind::ReverseBytes { value: operand, .. }
            | InstKind::Cast { value: operand, .. }
            | InstKind::Bitcast { value: operand }
            | InstKind::SetState { value: operand, .. }
            | InstKind::NzcvFromLogic { value: operand } => f(operand),
            InstKind::Shift { value, amount, .. } | InstKind::Rotate { value, amount, .. } => {
                f(value);
                f(amount);
            }
            InstKind::Select {
                cond,
                then_value,
                else_value,
            } => {
                f(cond);
                f(then_value);
                f(else_value);
            }
            InstKind::Load { addr, .. } => f(addr),
            InstKind::Store { addr, value, .. } => {
                f(addr);
                f(value);
            }
            InstKind::AtomicRmw {
                addr,
                operand,
                operand2,
                ..
            } => {
                f(addr);
                f(operand);
                if let Some(operand2) = operand2 {
                    f(operand2);
                }
            }
            InstKind::ExclusiveLoad { addr, .. } => f(addr),
            InstKind::ExclusiveStore { addr, value, .. } => {
                f(addr);
                f(value);
            }
            InstKind::FpUnary { value, .. }
            | InstKind::FpConvert { value, .. }
            | InstKind::FpVectorUnary { value, .. }
            | InstKind::FpVectorConvert { value, .. }
            | InstKind::FpVectorFixedConvert { value, .. } => f(value),
            InstKind::FpBinary { lhs, rhs, .. }
            | InstKind::FpCmp { lhs, rhs, .. }
            | InstKind::FpVectorBinary { lhs, rhs, .. }
            | InstKind::FpVectorCmp { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            InstKind::FpFma { a, b, c, .. } | InstKind::FpVectorFma { a, b, c, .. } => {
                f(a);
                f(b);
                f(c);
            }
            InstKind::NzcvFromBits { n, z, c, v } => {
                f(n);
                f(z);
                f(c);
                f(v);
            }
            InstKind::NzcvTest { nzcv, .. } | InstKind::Cond { nzcv, .. } => f(nzcv),
            InstKind::VectorBin { lhs, rhs, .. } | InstKind::VectorPairwise { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            InstKind::VectorDup { value, .. }
            | InstKind::VectorCmpZero { value, .. }
            | InstKind::VectorReduce { value, .. } => f(value),
            InstKind::VectorLaneExtract { value, .. } => f(value),
            InstKind::VectorTable {
                table,
                index,
                merge,
                ..
            } => {
                for value in table.iter_mut().flatten() {
                    f(value);
                }
                f(index);
                if let Some(merge) = merge {
                    f(merge);
                }
            }
            InstKind::VectorLaneInsert { vector, value, .. } => {
                f(vector);
                f(value);
            }
            InstKind::VectorExt { lhs, rhs, .. }
            | InstKind::VectorPermute { lhs, rhs, .. }
            | InstKind::VectorCmp { lhs, rhs, .. }
            | InstKind::VectorMulLong { lhs, rhs, .. } => {
                f(lhs);
                f(rhs);
            }
            InstKind::VectorShiftLong { value, .. } => f(value),
            InstKind::VectorShiftReg { value, amount, .. } => {
                f(value);
                f(amount);
            }
            InstKind::VectorMulAdd {
                addend, lhs, rhs, ..
            } => {
                f(addend);
                f(lhs);
                f(rhs);
            }
            InstKind::VectorShiftImm { value, insert, .. } => {
                f(value);
                if let Some(insert) = insert {
                    f(insert);
                }
            }
        }
        if let InstKind::NzcvFromBin {
            carry_in: Some(carry),
            ..
        } = self
        {
            f(carry);
        }
    }
}

/// The target of a call terminator.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CallTarget {
    /// A direct guest entry point.
    Direct {
        /// Guest PC of the callee.
        pc: u64,
    },
    /// An indirect call through a 64-bit value.
    Indirect(ValueId),
    /// A runtime helper identified by its helper-table index.
    Helper {
        /// Helper-table index.
        id: u32,
    },
}

/// A block terminator.
///
/// Every terminator carries a `StateMapId`. Even `Unreachable` has one so that a trap or a
/// debugger stop at an otherwise dead block still has a complete recovery description.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Terminator {
    /// No successor.
    Unreachable {
        /// State map for the stop.
        state: StateMapId,
    },
    /// Unconditional branch to a block with block arguments.
    Br {
        /// Target block.
        target: BlockId,
        /// Values for the target's parameters.
        args: Vec<ValueId>,
        /// State map for the edge.
        state: StateMapId,
    },
    /// Conditional branch.
    CondBr {
        /// `i1` condition.
        cond: ValueId,
        /// Target when true.
        then_block: BlockId,
        /// Arguments for the true edge.
        then_args: Vec<ValueId>,
        /// Target when false.
        else_block: BlockId,
        /// Arguments for the false edge.
        else_args: Vec<ValueId>,
        /// State map for the edge.
        state: StateMapId,
    },
    /// Return to the caller.
    Ret {
        /// Returned values; types must match the function's return types.
        values: Vec<ValueId>,
        /// State map at the return.
        state: StateMapId,
    },
    /// A call that returns to a continuation block.
    ///
    /// The callee's return values are not modelled yet; a later revision adds a continuation
    /// block parameter list for them. The call is a terminator because it can fail to return and
    /// therefore needs a state map.
    Call {
        /// Callee.
        target: CallTarget,
        /// Call arguments.
        args: Vec<ValueId>,
        /// Continuation block.
        next: BlockId,
        /// Arguments for the continuation's parameters.
        next_args: Vec<ValueId>,
        /// State map at the call.
        state: StateMapId,
    },
}

impl Terminator {
    /// The state map attached to this terminator.
    pub const fn state_map(&self) -> StateMapId {
        match self {
            Terminator::Unreachable { state }
            | Terminator::Br { state, .. }
            | Terminator::CondBr { state, .. }
            | Terminator::Ret { state, .. }
            | Terminator::Call { state, .. } => *state,
        }
    }

    /// Calls `f` for every SSA operand, excluding state-map entries.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Terminator::Unreachable { .. } => {}
            Terminator::Br { args, .. } => {
                for arg in args {
                    f(*arg);
                }
            }
            Terminator::CondBr {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(*cond);
                for arg in then_args {
                    f(*arg);
                }
                for arg in else_args {
                    f(*arg);
                }
            }
            Terminator::Ret { values, .. } => {
                for value in values {
                    f(*value);
                }
            }
            Terminator::Call {
                target,
                args,
                next_args,
                ..
            } => {
                if let CallTarget::Indirect(value) = target {
                    f(*value);
                }
                for arg in args {
                    f(*arg);
                }
                for arg in next_args {
                    f(*arg);
                }
            }
        }
    }

    /// Calls `f` for every SSA operand, with mutable access.
    pub fn for_each_use_mut(&mut self, mut f: impl FnMut(&mut ValueId)) {
        match self {
            Terminator::Unreachable { .. } => {}
            Terminator::Br { args, .. } => {
                for arg in args {
                    f(arg);
                }
            }
            Terminator::CondBr {
                cond,
                then_args,
                else_args,
                ..
            } => {
                f(cond);
                for arg in then_args {
                    f(arg);
                }
                for arg in else_args {
                    f(arg);
                }
            }
            Terminator::Ret { values, .. } => {
                for value in values {
                    f(value);
                }
            }
            Terminator::Call {
                target,
                args,
                next_args,
                ..
            } => {
                if let CallTarget::Indirect(value) = target {
                    f(value);
                }
                for arg in args {
                    f(arg);
                }
                for arg in next_args {
                    f(arg);
                }
            }
        }
    }

    /// Calls `f` for every outgoing edge and its argument list.
    pub fn for_each_edge(&self, mut f: impl FnMut(BlockId, &[ValueId])) {
        match self {
            Terminator::Unreachable { .. } | Terminator::Ret { .. } => {}
            Terminator::Br { target, args, .. } => f(*target, args),
            Terminator::CondBr {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                f(*then_block, then_args);
                f(*else_block, else_args);
            }
            Terminator::Call {
                next, next_args, ..
            } => f(*next, next_args),
        }
    }

    /// The argument list for an edge to `target`, if one exists.
    ///
    /// When both arms of a `CondBr` target the same block, the true edge's arguments are
    /// returned; use `for_each_edge` when both matter.
    pub fn args_for(&self, target: BlockId) -> Option<&[ValueId]> {
        match self {
            Terminator::Unreachable { .. } | Terminator::Ret { .. } => None,
            Terminator::Br {
                target: to, args, ..
            } => {
                if *to == target {
                    Some(args)
                } else {
                    None
                }
            }
            Terminator::CondBr {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                if *then_block == target {
                    Some(then_args)
                } else if *else_block == target {
                    Some(else_args)
                } else {
                    None
                }
            }
            Terminator::Call {
                next, next_args, ..
            } => {
                if *next == target {
                    Some(next_args)
                } else {
                    None
                }
            }
        }
    }

    /// Removes argument `index` from every edge to `target`.
    pub(crate) fn remove_edge_arg(&mut self, target: BlockId, index: usize) {
        match self {
            Terminator::Unreachable { .. } | Terminator::Ret { .. } => {}
            Terminator::Br {
                target: to, args, ..
            } => {
                if *to == target && index < args.len() {
                    let _ = args.remove(index);
                }
            }
            Terminator::CondBr {
                then_block,
                then_args,
                else_block,
                else_args,
                ..
            } => {
                if *then_block == target && index < then_args.len() {
                    let _ = then_args.remove(index);
                }
                if *else_block == target && index < else_args.len() {
                    let _ = else_args.remove(index);
                }
            }
            Terminator::Call {
                next, next_args, ..
            } => {
                if *next == target && index < next_args.len() {
                    let _ = next_args.remove(index);
                }
            }
        }
    }
}

/// A basic block.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Block {
    id: BlockId,
    params: Vec<ValueId>,
    insts: Vec<InstId>,
    term: Option<Terminator>,
}

impl Block {
    fn new(id: BlockId) -> Self {
        Block {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: None,
        }
    }

    /// The block's id.
    pub const fn id(&self) -> BlockId {
        self.id
    }

    /// The block's parameters, in order.
    pub fn params(&self) -> &[ValueId] {
        &self.params
    }

    /// The block's instructions, in order.
    pub fn insts(&self) -> &[InstId] {
        &self.insts
    }

    /// The block's terminator, if it has one.
    pub fn terminator(&self) -> Option<&Terminator> {
        self.term.as_ref()
    }
}

/// An instruction.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Inst {
    kind: InstKind,
    result: Option<ValueId>,
    removed: bool,
}

impl Inst {
    /// The instruction kind.
    pub const fn kind(&self) -> InstKind {
        self.kind
    }

    /// The result value, if this instruction defines one.
    pub const fn result(&self) -> Option<ValueId> {
        self.result
    }

    /// Whether this instruction has been removed from its block.
    pub const fn is_removed(&self) -> bool {
        self.removed
    }
}

/// How a value is defined.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueDef {
    /// Defined by an instruction.
    Inst(InstId),
    /// A block parameter at the given index.
    BlockParam {
        /// Owning block.
        block: BlockId,
        /// Parameter index.
        index: u32,
    },
    /// The definition was deleted; the value must not be used.
    Dead,
}

/// A value.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Value {
    ty: Type,
    def: ValueDef,
}

impl Value {
    /// The value's type.
    pub const fn ty(&self) -> Type {
        self.ty
    }

    /// The definition site.
    pub const fn def(&self) -> ValueDef {
        self.def
    }
}

/// One use of a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UseSite {
    /// Operand `operand` of an instruction.
    InstOperand {
        /// User instruction.
        inst: InstId,
        /// Operand ordinal.
        operand: u16,
    },
    /// Operand `operand` of a terminator attached to `block`.
    Terminator {
        /// Block owning the terminator.
        block: BlockId,
        /// Operand ordinal.
        operand: u16,
    },
    /// A `Value` entry of a state map.
    StateMapEntry {
        /// Map containing the entry.
        map: StateMapId,
        /// Entry index.
        index: u16,
    },
    /// A `Value` entry of a recovery map.
    RecoveryMapEntry {
        /// Map containing the entry.
        map: RecoveryMapId,
        /// Entry index.
        index: u16,
    },
}

impl UseSite {
    /// The instruction, if this is an instruction operand.
    pub const fn inst(self) -> Option<InstId> {
        match self {
            UseSite::InstOperand { inst, .. } => Some(inst),
            _ => None,
        }
    }
}

/// A computed uses table.
///
/// The table is built on demand by `Function::use_table` (scanning is cheap for region-sized
/// functions and avoids stale incremental state). State-map and recovery-map entries are counted
/// once per reference from an exit/memory operation.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct UseTable {
    uses: Vec<Vec<UseSite>>,
}

impl UseTable {
    /// Number of uses of `value`.
    pub fn count(&self, value: ValueId) -> usize {
        self.uses
            .get(value.index())
            .map(|sites| sites.len())
            .unwrap_or(0)
    }

    /// The use sites of `value`.
    pub fn sites(&self, value: ValueId) -> &[UseSite] {
        self.uses
            .get(value.index())
            .map(|sites| sites.as_slice())
            .unwrap_or(&[])
    }

    /// Total number of recorded use sites.
    pub fn total(&self) -> usize {
        self.uses.iter().map(|sites| sites.len()).sum()
    }

    fn record(&mut self, value: ValueId, site: UseSite) {
        if let Some(slot) = self.uses.get_mut(value.index()) {
            slot.push(site);
        }
    }
}

/// A single-entry SSA function/region.
#[derive(Clone, Debug)]
pub struct Function {
    name: String,
    entry: BlockId,
    live_out: LiveSet,
    return_types: Vec<Type>,
    z_type: Type,
    p_type: Type,
    blocks: Vec<Block>,
    insts: Vec<Inst>,
    values: Vec<Value>,
    state_maps: Vec<StateMap>,
    recovery_maps: Vec<RecoveryMap>,
}

impl Function {
    /// Creates a function with one empty entry block (no parameters, no terminator).
    pub fn new(name: impl Into<String>, live_out: LiveSet, return_types: Vec<Type>) -> Self {
        let entry = BlockId::from_raw(0);
        let blocks = alloc::vec![Block::new(entry)];
        Function {
            name: name.into(),
            entry,
            live_out,
            return_types,
            z_type: Type::V128_I8,
            p_type: Type::PRED8,
            blocks,
            insts: Vec::new(),
            values: Vec::new(),
            state_maps: Vec::new(),
            recovery_maps: Vec::new(),
        }
    }

    /// The function/region name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The set of guest-state keys that must be described at every exit.
    pub fn live_out(&self) -> &LiveSet {
        &self.live_out
    }

    /// Replaces the live-out set.
    pub fn set_live_out(&mut self, live_out: LiveSet) {
        self.live_out = live_out;
    }

    /// The declared return types.
    pub fn return_types(&self) -> &[Type] {
        &self.return_types
    }

    /// The SVE vector type used by Z-register operations.
    pub fn z_type(&self) -> Type {
        self.z_type
    }

    /// Sets the SVE vector type. The type must be a vector with 128, 256 or 512 bits.
    pub fn set_z_type(&mut self, ty: Type) -> Result<(), IrError> {
        if ty.is_vector() {
            self.z_type = ty;
            Ok(())
        } else {
            Err(IrError::new(
                IrErrorKind::TypeMismatch,
                "Z-register type must be a vector",
            ))
        }
    }

    /// The SVE predicate type used by P-register operations.
    pub fn p_type(&self) -> Type {
        self.p_type
    }

    /// Sets the SVE predicate type.
    pub fn set_p_type(&mut self, ty: Type) -> Result<(), IrError> {
        if ty.is_pred() {
            self.p_type = ty;
            Ok(())
        } else {
            Err(IrError::new(
                IrErrorKind::TypeMismatch,
                "P-register type must be a predicate",
            ))
        }
    }

    /// The entry block.
    pub const fn entry(&self) -> BlockId {
        self.entry
    }

    /// Number of blocks.
    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Number of values in the value arena (including dead ones).
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Number of instructions in the instruction arena (including removed ones).
    pub fn inst_count(&self) -> usize {
        self.insts.len()
    }

    /// Number of state maps.
    pub fn state_map_count(&self) -> usize {
        self.state_maps.len()
    }

    /// Number of recovery maps.
    pub fn recovery_map_count(&self) -> usize {
        self.recovery_maps.len()
    }

    /// All blocks, in arena order.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// A block by id.
    pub fn block(&self, id: BlockId) -> Option<&Block> {
        self.blocks.get(id.index())
    }

    /// A block's parameters.
    pub fn block_params(&self, id: BlockId) -> Option<&[ValueId]> {
        self.block(id).map(Block::params)
    }

    /// A block's instructions.
    pub fn insts(&self, id: BlockId) -> Option<&[InstId]> {
        self.block(id).map(Block::insts)
    }

    /// A block's terminator.
    pub fn terminator(&self, id: BlockId) -> Option<&Terminator> {
        self.block(id).and_then(Block::terminator)
    }

    /// A value by id.
    pub fn value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id.index())
    }

    /// A value's type.
    pub fn value_type(&self, id: ValueId) -> Option<Type> {
        self.value(id).map(Value::ty)
    }

    /// A value's definition.
    pub fn value_def(&self, id: ValueId) -> Option<ValueDef> {
        self.value(id).map(Value::def)
    }

    /// The defining instruction of a value, if it is instruction-defined.
    pub fn def_inst(&self, id: ValueId) -> Option<InstId> {
        match self.value_def(id)? {
            ValueDef::Inst(inst) => Some(inst),
            _ => None,
        }
    }

    /// An instruction by id. Removed instructions are not visible.
    pub fn inst(&self, id: InstId) -> Option<&Inst> {
        self.insts.get(id.index()).filter(|inst| !inst.removed)
    }

    /// The result value of an instruction.
    pub fn inst_result(&self, id: InstId) -> Option<ValueId> {
        self.inst(id).and_then(Inst::result)
    }

    /// A state map by id.
    pub fn state_map(&self, id: StateMapId) -> Option<&StateMap> {
        self.state_maps.get(id.index())
    }

    /// A recovery map by id.
    pub fn recovery_map(&self, id: RecoveryMapId) -> Option<&RecoveryMap> {
        self.recovery_maps.get(id.index())
    }

    /// The constant payload of a value, if it is defined by a `constant` instruction.
    pub fn constant_value(&self, id: ValueId) -> Option<Constant> {
        let inst = self.inst(self.def_inst(id)?)?;
        match inst.kind {
            InstKind::Constant(value) => Some(value),
            _ => None,
        }
    }

    /// Finds an instruction's block and position.
    pub fn inst_location(&self, id: InstId) -> Option<(BlockId, usize)> {
        for block in &self.blocks {
            if let Some(index) = block.insts.iter().position(|candidate| *candidate == id) {
                return Some((block.id, index));
            }
        }
        None
    }

    /// Adds a block with the given parameter types. It starts without a terminator.
    pub fn add_block(&mut self, params: &[Type]) -> BlockId {
        let id = BlockId::from_raw(self.blocks.len() as u32);
        self.blocks.push(Block::new(id));
        for ty in params {
            let _ = self.add_block_param(id, *ty);
        }
        id
    }

    /// Adds a parameter to a block that has not been terminated yet.
    pub fn add_block_param(&mut self, block: BlockId, ty: Type) -> Result<ValueId, IrError> {
        let id = block;
        let target = self.blocks.get_mut(id.index()).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidBlock,
                alloc::format!("{id} does not exist"),
            )
        })?;
        if target.term.is_some() {
            return Err(IrError::new(
                IrErrorKind::BlockTerminated,
                alloc::format!("cannot add a parameter to terminated block {id}"),
            ));
        }
        let value = ValueId::from_raw(self.values.len() as u32);
        let index = target.params.len() as u32;
        target.params.push(value);
        self.values.push(Value {
            ty,
            def: ValueDef::BlockParam { block: id, index },
        });
        Ok(value)
    }

    /// Adds a state map.
    pub fn add_state_map(&mut self, map: StateMap) -> StateMapId {
        let id = StateMapId::from_raw(self.state_maps.len() as u32);
        self.state_maps.push(map);
        id
    }

    /// Adds a recovery map.
    pub fn add_recovery_map(&mut self, map: RecoveryMap) -> RecoveryMapId {
        let id = RecoveryMapId::from_raw(self.recovery_maps.len() as u32);
        self.recovery_maps.push(map);
        id
    }

    /// Inserts an instruction at `index` in `block`.
    ///
    /// The instruction is always inserted before the terminator (the terminator is stored
    /// separately). A result value is allocated when `result_ty` is `Some`.
    pub fn insert_inst(
        &mut self,
        block: BlockId,
        index: usize,
        kind: InstKind,
        result_ty: Option<Type>,
    ) -> Result<InstId, IrError> {
        let target = self.blocks.get(block.index()).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidBlock,
                alloc::format!("{block} does not exist"),
            )
        })?;
        if index > target.insts.len() {
            return Err(IrError::new(
                IrErrorKind::OutOfRange,
                alloc::format!("insert index {index} is past the end of {block}"),
            ));
        }
        let inst = InstId::from_raw(self.insts.len() as u32);
        let result = result_ty.map(|ty| {
            let value = ValueId::from_raw(self.values.len() as u32);
            self.values.push(Value {
                ty,
                def: ValueDef::Inst(inst),
            });
            value
        });
        self.insts.push(Inst {
            kind,
            result,
            removed: false,
        });
        if let Some(target) = self.blocks.get_mut(block.index()) {
            target.insts.insert(index, inst);
        }
        Ok(inst)
    }

    /// Appends an instruction to the end of `block` (before any terminator).
    pub fn append_inst(
        &mut self,
        block: BlockId,
        kind: InstKind,
        result_ty: Option<Type>,
    ) -> Result<InstId, IrError> {
        let len = self
            .block(block)
            .ok_or_else(|| {
                IrError::new(
                    IrErrorKind::InvalidBlock,
                    alloc::format!("{block} does not exist"),
                )
            })?
            .insts
            .len();
        self.insert_inst(block, len, kind, result_ty)
    }

    /// Replaces a block's terminator. The previous terminator (if any) is discarded.
    pub fn set_terminator(
        &mut self,
        block: BlockId,
        terminator: Terminator,
    ) -> Result<(), IrError> {
        let target = self.blocks.get_mut(block.index()).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidBlock,
                alloc::format!("{block} does not exist"),
            )
        })?;
        target.term = Some(terminator);
        Ok(())
    }

    /// Replaces an instruction's kind without changing its result value or type.
    pub fn set_inst_kind(&mut self, inst: InstId, kind: InstKind) -> Result<(), IrError> {
        let target = self.insts.get_mut(inst.index()).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidInst,
                alloc::format!("{inst} does not exist"),
            )
        })?;
        if target.removed {
            return Err(IrError::new(
                IrErrorKind::InvalidInst,
                alloc::format!("{inst} has been removed"),
            ));
        }
        target.kind = kind;
        Ok(())
    }

    /// Removes an instruction whose result has no uses.
    ///
    /// The instruction stays in the arena (so ids remain stable) but is marked removed, and its
    /// result value becomes `Dead`. The verifier rejects any surviving use of a dead value.
    pub fn remove_inst(&mut self, inst: InstId) -> Result<(), IrError> {
        let (block, index) = self.inst_location(inst).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidInst,
                alloc::format!("{inst} is not in any block"),
            )
        })?;
        if let Some(result) = self.inst_result(inst) {
            let uses = self.use_table();
            if uses.count(result) != 0 {
                return Err(IrError::new(
                    IrErrorKind::InstInUse,
                    alloc::format!("{inst} still defines used value {result}"),
                ));
            }
            if let Some(value) = self.values.get_mut(result.index()) {
                value.def = ValueDef::Dead;
            }
        }
        if let Some(target) = self.blocks.get_mut(block.index())
            && index < target.insts.len()
        {
            let _ = target.insts.remove(index);
        }
        if let Some(target) = self.insts.get_mut(inst.index()) {
            target.removed = true;
        }
        Ok(())
    }

    /// Moves an instruction to `target_index` in `target_block`.
    pub fn move_inst(
        &mut self,
        inst: InstId,
        target_block: BlockId,
        target_index: usize,
    ) -> Result<(), IrError> {
        let (source_block, source_index) = self.inst_location(inst).ok_or_else(|| {
            IrError::new(
                IrErrorKind::InvalidInst,
                alloc::format!("{inst} is not in any block"),
            )
        })?;
        let target_len = self
            .block(target_block)
            .ok_or_else(|| {
                IrError::new(
                    IrErrorKind::InvalidBlock,
                    alloc::format!("{target_block} does not exist"),
                )
            })?
            .insts
            .len();
        if target_index > target_len {
            return Err(IrError::new(
                IrErrorKind::OutOfRange,
                alloc::format!("move index {target_index} is past the end of {target_block}"),
            ));
        }
        if let Some(source) = self.blocks.get_mut(source_block.index())
            && source_index < source.insts.len()
        {
            let _ = source.insts.remove(source_index);
        }
        let mut index = target_index;
        if source_block == target_block && source_index < index {
            index -= 1;
        }
        if let Some(target) = self.blocks.get_mut(target_block.index()) {
            let len = target.insts.len();
            if index > len {
                index = len;
            }
            target.insts.insert(index, inst);
        }
        Ok(())
    }

    /// Removes a block parameter and the corresponding argument from every incoming edge.
    ///
    /// The parameter's value becomes `Dead`; callers must first replace all uses (the coalescing
    /// pass does). Parameters of the entry block are function arguments and are rejected.
    pub fn remove_block_param(&mut self, block: BlockId, index: usize) -> Result<(), IrError> {
        if block == self.entry {
            return Err(IrError::new(
                IrErrorKind::InvalidBlockParam,
                "the entry block's parameters are function arguments",
            ));
        }
        let len = self
            .block(block)
            .ok_or_else(|| {
                IrError::new(
                    IrErrorKind::InvalidBlock,
                    alloc::format!("{block} does not exist"),
                )
            })?
            .params
            .len();
        if index >= len {
            return Err(IrError::new(
                IrErrorKind::OutOfRange,
                alloc::format!("parameter index {index} is out of range for {block}"),
            ));
        }
        let removed = if let Some(target) = self.blocks.get_mut(block.index()) {
            Some(target.params.remove(index))
        } else {
            None
        };
        if let Some(removed) = removed
            && let Some(value) = self.values.get_mut(removed.index())
        {
            value.def = ValueDef::Dead;
        }
        for position in index..len.saturating_sub(1) {
            let value = self
                .blocks
                .get(block.index())
                .and_then(|target| target.params.get(position))
                .copied();
            if let Some(value) = value
                && let Some(slot) = self.values.get_mut(value.index())
            {
                slot.def = ValueDef::BlockParam {
                    block,
                    index: position as u32,
                };
            }
        }
        for block_index in 0..self.blocks.len() {
            if let Some(target) = self.blocks.get_mut(block_index)
                && let Some(term) = target.term.as_mut()
            {
                term.remove_edge_arg(block, index);
            }
        }
        Ok(())
    }

    /// Replaces every use of `old` with `new`, including state-map and recovery-map entries.
    ///
    /// Returns the number of rewritten use sites. Dominance is not rechecked here; the verifier
    /// must validate the result. Passes use this only when the replacement dominates every old use.
    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) -> usize {
        if old == new {
            return 0;
        }
        let mut replaced = 0usize;
        for block in &mut self.blocks {
            for inst in &mut block.insts {
                if let Some(target) = self.insts.get_mut(inst.index()) {
                    target.kind.for_each_use_mut(|value| {
                        if *value == old {
                            *value = new;
                            replaced += 1;
                        }
                    });
                }
            }
            if let Some(term) = block.term.as_mut() {
                term.for_each_use_mut(|value| {
                    if *value == old {
                        *value = new;
                        replaced += 1;
                    }
                });
            }
        }
        for map in &mut self.state_maps {
            for entry in map.entries_mut() {
                if let StateLocation::Value(value) = &mut entry.location
                    && *value == old
                {
                    *value = new;
                    replaced += 1;
                }
            }
        }
        for map in &mut self.recovery_maps {
            for entry in map.entries_mut() {
                if let StateLocation::Value(value) = &mut entry.location
                    && *value == old
                {
                    *value = new;
                    replaced += 1;
                }
            }
        }
        replaced
    }

    /// Builds the uses table.
    pub fn use_table(&self) -> UseTable {
        let mut table = UseTable {
            uses: (0..self.values.len()).map(|_| Vec::new()).collect(),
        };
        for block in &self.blocks {
            for inst_id in &block.insts {
                if let Some(inst) = self.insts.get(inst_id.index()) {
                    if inst.removed {
                        continue;
                    }
                    let mut ordinal = 0u16;
                    inst.kind.for_each_use(|value| {
                        table.record(
                            value,
                            UseSite::InstOperand {
                                inst: *inst_id,
                                operand: ordinal,
                            },
                        );
                        ordinal = ordinal.saturating_add(1);
                    });
                    if let Some(mem) = inst.kind.memory_attrs()
                        && let Some(map) = self.recovery_maps.get(mem.recovery.index())
                    {
                        for (index, entry) in map.entries().iter().enumerate() {
                            if let StateLocation::Value(value) = entry.location {
                                table.record(
                                    value,
                                    UseSite::RecoveryMapEntry {
                                        map: mem.recovery,
                                        index: index as u16,
                                    },
                                );
                            }
                        }
                    }
                }
            }
            if let Some(term) = block.term.as_ref() {
                let mut ordinal = 0u16;
                term.for_each_use(|value| {
                    table.record(
                        value,
                        UseSite::Terminator {
                            block: block.id,
                            operand: ordinal,
                        },
                    );
                    ordinal = ordinal.saturating_add(1);
                });
                if let Some(map) = self.state_maps.get(term.state_map().index()) {
                    for (index, entry) in map.entries().iter().enumerate() {
                        if let StateLocation::Value(value) = entry.location {
                            table.record(
                                value,
                                UseSite::StateMapEntry {
                                    map: term.state_map(),
                                    index: index as u16,
                                },
                            );
                        }
                    }
                }
            }
        }
        table
    }

    /// The incoming argument for `arg_index` on every edge to `target`.
    ///
    /// Returns `None` for an edge whose argument list is too short.
    pub fn incoming_args(&self, target: BlockId, arg_index: usize) -> Vec<Option<ValueId>> {
        let mut out = Vec::new();
        for block in &self.blocks {
            if let Some(term) = block.term.as_ref() {
                term.for_each_edge(|successor, args| {
                    if successor == target {
                        out.push(args.get(arg_index).copied());
                    }
                });
            }
        }
        out
    }

    /// The distinct predecessor blocks of `target`.
    pub fn predecessors(&self, target: BlockId) -> Vec<BlockId> {
        let mut out = Vec::new();
        for block in &self.blocks {
            if let Some(term) = block.term.as_ref() {
                term.for_each_edge(|successor, _| {
                    if successor == target && !out.contains(&block.id) {
                        out.push(block.id);
                    }
                });
            }
        }
        out
    }

    /// The successor blocks of `block`.
    pub fn successors(&self, block: BlockId) -> Vec<BlockId> {
        let mut out = Vec::new();
        if let Some(term) = self.terminator(block) {
            term.for_each_edge(|successor, _| {
                if !out.contains(&successor) {
                    out.push(successor);
                }
            });
        }
        out
    }

    /// Whether `a` dominates `b` in the reachable CFG.
    ///
    /// Blocks are considered dominated by themselves when reachable. Unreachable blocks have no
    /// dominance relationship, so `false` is returned for them.
    pub fn dominates_block(&self, a: BlockId, b: BlockId) -> bool {
        crate::dom::compute(self).dominates(a, b)
    }

    /// The canonical type for a state key.
    pub fn state_key_type(&self, key: StateKey) -> Option<Type> {
        key.ty(self)
    }

    /// Whether a value type may be stored into `key`.
    pub fn state_key_accepts(&self, key: StateKey, ty: Type) -> bool {
        match key {
            StateKey::Reg(reg) if reg < 31 => ty == Type::I64,
            StateKey::Sp => ty == Type::I64,
            // A V register is an untyped 128-bit container, so only the scalar i128 is accepted.
            // (An equal-width vector view is a bitcast, not a state write.)
            StateKey::V(reg) if reg < 32 => ty == Type::I128,
            StateKey::Z(reg) if reg < 32 => ty == self.z_type,
            StateKey::P(reg) if reg < 16 => ty == self.p_type,
            StateKey::Nzcv => ty.is_nzcv(),
            StateKey::Fpcr | StateKey::Fpsr => ty == Type::I32,
            StateKey::TpidrEl0 => ty == Type::I64,
            _ => false,
        }
    }
}
