//! The guest-to-host register map policy.
//!
//! AArch64 has 31 GPRs plus SP; an x86-64 host has 16 GPRs. The T1 calling convention already
//! spends `RSP` (host stack) and `RDI` (state pointer), and the templates
//! use `RAX`, `RCX`, `RDX` and `R10`/`R11` as scratch. The invocation frame has no register:
//! generated code loads its pointer from `CpuState::jit_frame` where it needs one
//! ([`crate::call`]). That leaves six System V
//! *callee-saved* GPRs plus three caller-saved registers as homes:
//!
//! | Guest | Host  | Why |
//! |-------|-------|-----|
//! | x0    | `rbx` | first argument and first result; the hottest register in most code |
//! | x1    | `r12` | second argument/result |
//! | x2    | `r13` | third argument/result |
//! | x3    | `r14` | fourth argument/result |
//! | x4    | `r15` | fifth argument/result, loop temporaries |
//! | x19   | `r8`  | the hottest unmapped register in the CoreMark profile |
//! | x20   | `r9`  | the next hottest, and a callee-saved guest local with long live ranges |
//! | x30   | `rsi` | the link register: written by every call, read by every return and saved and restored by every non-leaf function |
//! | SP    | `rbp` | every stack access becomes `[rbp + disp]` |
//!
//! `r8`..`r10` and `rsi` are caller-saved, so the root prologue neither pushes nor pops them: the Rust
//! caller of [`crate::T1::run_block`] cannot expect them to survive a call. They still carry
//! guest values across chained edges, paired host calls and shadow-map hits, exactly like a
//! callee-saved home, and the shared epilogue stores them back to `CpuState`. The compiler
//! decides preservation from the host register, not from which guest register it holds, so a
//! custom map can move a home to another free register without changing the ABI rules.
//!
//! The map is static and process-wide: every translated block uses the same assignment, so a
//! chained jump, a paired `BL`/`RET` and a shadow-map indirect hit enter the next block with
//! the homes already live and no shuffle. The root block of one [`crate::T1::run_block`]
//! invocation saves the callee-saved host registers on the host stack and loads every home from
//! `CpuState`; the shared epilogue spills every home back to `CpuState` and restores the host
//! stack. With chaining that prologue and epilogue are one out-of-line copy at the start of the
//! code cache ([`crate::T1Config::shared_home_sequences`]), and a block's root entry is a
//! five-byte `call` into it. With chaining off a block is only ever entered at its root, so both halves are
//! narrowed to the homes the block actually loads and writes (see `Compiler::home_masks`);
//! `CpuState` therefore remains the only architectural state the dispatcher, the T0 fallback
//! and the syscall layer see either way.
//!
//! Guest registers without a home stay in `CpuState` memory and are folded into host memory
//! operands, exactly as in [`RegisterMap::memory_only`]. That policy remains the kill switch:
//! it is always correct and the differential tests run both maps.

use rox_asm::Reg as HostReg;
use rox_state::XREGS;

/// Host registers that may hold a guest home.
///
/// `RBX`, `RBP` and `R12`..`R15` are the System V callee-saved GPRs. `R8`..`R10` are
/// caller-saved: the root prologue does not save them, but they carry guest values across
/// chained edges and paired host calls exactly like a callee-saved home, and the epilogue still
/// spills them to `CpuState`; `RSI` is caller-saved in the same way. `RSP` is the host stack,
/// `RDI` the state pointer, `R11` the indirect target and `RAX`/`RCX`/`RDX` are scratch, so
/// none of them can be a home.
pub const HOME_HOSTS: [HostReg; 10] = [
    HostReg::RBX,
    HostReg::RBP,
    HostReg::RSI,
    HostReg::R8,
    HostReg::R9,
    HostReg::R10,
    HostReg::R12,
    HostReg::R13,
    HostReg::R14,
    HostReg::R15,
];

/// FNV-1a 64-bit offset basis, used by the stable fingerprints in this crate.
pub(crate) const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
pub(crate) const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// Fold one byte into an FNV-1a hash.
pub(crate) const fn fnv_byte(hash: u64, byte: u8) -> u64 {
    (hash ^ byte as u64).wrapping_mul(FNV_PRIME)
}

/// Fold one little-endian `u64` into an FNV-1a hash.
pub(crate) const fn fnv_u64(mut hash: u64, value: u64) -> u64 {
    let mut shift = 0;
    while shift < 64 {
        hash = fnv_byte(hash, (value >> shift) as u8);
        shift += 8;
    }
    hash
}

/// Whether `host` is one of the registers a home may use.
pub fn is_home_host(host: HostReg) -> bool {
    HOME_HOSTS
        .iter()
        .any(|candidate| candidate.num() == host.num())
}

/// A static guest-to-host register assignment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RegisterMap {
    homes: [Option<HostReg>; XREGS],
    sp_home: Option<HostReg>,
}

impl RegisterMap {
    /// Every guest register lives in [`rox_state::CpuState`]; host registers are scratch only.
    ///
    /// This is the kill switch. It is always correct, needs no prologue or epilogue, and is what
    /// the differential tests compare [`RegisterMap::t1_default`] against.
    pub fn memory_only() -> RegisterMap {
        RegisterMap {
            homes: [None; XREGS],
            sp_home: None,
        }
    }

    /// The static T1 map: `x0`..`x4`, `x19`, `x20`, `x30` and `SP`.
    ///
    /// | Guest | Host  |
    /// |-------|-------|
    /// | SP    | `rbp` |
    /// | x0    | `rbx` |
    /// | x1    | `r12` |
    /// | x2    | `r13` |
    /// | x3    | `r14` |
    /// | x4    | `r15` |
    /// | x19   | `r8`  |
    /// | x20   | `r9`  |
    /// | x30   | `rsi` |
    ///
    /// `rax`/`rcx`/`rdx` stay scratch (mul/div, shifts, flag parking, the exit code),
    /// `r10` parks the `lahf` flag save and `r11` holds the indirect target, `rdi` is the
    /// state pointer and `rsp` the host stack. `rsi` was the call-frame pointer until the frame
    /// moved behind `CpuState::jit_frame`; the link register takes it because every call
    /// writes x30, every return reads it and every non-leaf function saves and restores it.
    /// Everything not listed stays in `CpuState` memory and is folded into host memory
    /// operands. x19 and x20 are the two hottest registers without a callee-saved home in the
    /// CoreMark register-pressure profile; they take the only two free host registers that do
    /// not collide with the `lahf` save (`r10`) or the indirect target (`r11`).
    ///
    /// The map is also the inter-block calling convention: every block body expects these homes
    /// to hold the guest values on entry and to still hold them on a chained, paired or
    /// shadow-map edge. Only the root entry of a [`crate::T1::run_block`] invocation loads them
    /// from `CpuState`, and only the shared epilogue stores them back.
    pub fn t1_default() -> RegisterMap {
        let mut homes = [None; XREGS];
        homes[0] = Some(HostReg::RBX);
        homes[1] = Some(HostReg::R12);
        homes[2] = Some(HostReg::R13);
        homes[3] = Some(HostReg::R14);
        homes[4] = Some(HostReg::R15);
        // The two hottest unmapped registers in the CoreMark profile. They take the only free
        // host registers that are neither the lahf parking slot (r10) nor the indirect target
        // (r11); see the register-pressure A/B in tests/coremark.rs.
        homes[19] = Some(HostReg::R8);
        homes[20] = Some(HostReg::R9);
        homes[30] = Some(HostReg::RSI);
        RegisterMap {
            homes,
            sp_home: Some(HostReg::RBP),
        }
    }

    /// Build a map from explicit guest/host pairs, for measured experiments.
    ///
    /// Returns `None` when a guest number is out of range, a guest or host is assigned twice,
    /// or the result is not an [`RegisterMap::is_supported`] map. The default map is the
    /// production choice; this constructor exists so an A/B can measure another assignment
    /// without changing the default, and so the differential tests can run one.
    ///
    /// # Homes and the host ABI
    ///
    /// [`HOME_HOSTS`] contains both System V callee-saved registers and `r8`..`r10`, which
    /// are caller-saved. A caller-saved home does not need a `push`/`pop` in the root
    /// prologue (the Rust caller cannot expect it to survive), but it does need the same
    /// load-at-root and store-at-epilogue treatment as any other home. The compiler decides
    /// which homes to preserve from the host register itself, not from the map.
    pub fn from_homes(homes: &[(u8, HostReg)], sp_home: Option<HostReg>) -> Option<RegisterMap> {
        let mut map = RegisterMap {
            homes: [None; XREGS],
            sp_home,
        };
        for &(guest, host) in homes {
            if guest as usize >= XREGS || map.homes[guest as usize].is_some() {
                return None;
            }
            map.homes[guest as usize] = Some(host);
        }
        map.is_supported().then_some(map)
    }

    /// The host home of guest `Xn`, if it has one.
    ///
    /// Returns `None` for `n >= 31` and for registers that stay in `CpuState`.
    pub fn home(&self, guest: u8) -> Option<HostReg> {
        self.homes.get(guest as usize).copied().flatten()
    }

    /// The host home of guest `SP`, if it has one.
    pub fn sp_home(&self) -> Option<HostReg> {
        self.sp_home
    }

    /// Every mapped guest register and its host home, in guest order.
    ///
    /// Guest 31 (SP) is reported by [`RegisterMap::sp_home`] instead.
    pub fn mapped(&self) -> impl Iterator<Item = (u8, HostReg)> + '_ {
        self.homes
            .iter()
            .enumerate()
            .filter_map(|(guest, home)| home.map(|home| (guest as u8, home)))
    }

    /// Whether every guest register is in memory, which is the kill-switch policy.
    pub fn is_memory_only(&self) -> bool {
        self.sp_home.is_none() && self.homes.iter().all(Option::is_none)
    }

    /// A stable fingerprint of this assignment, for the persistent cache header.
    ///
    /// Two maps with the same fingerprint assign the same host registers to the same guest
    /// registers, so code compiled with one is valid under the other. The value is
    /// deterministic across processes and builds: it is an FNV-1a hash of the guest/host pairs,
    /// not of the struct layout.
    pub fn fingerprint(&self) -> u64 {
        let mut hash = FNV_OFFSET;
        for (guest, host) in self.mapped() {
            hash = fnv_byte(hash, guest);
            hash = fnv_byte(hash, host.num());
        }
        hash = fnv_byte(hash, u8::MAX);
        if let Some(sp) = self.sp_home {
            hash = fnv_byte(hash, sp.num());
        }
        hash
    }

    /// Whether T1 can implement this map.
    ///
    /// A home must be one of [`HOME_HOSTS`] and no two guest registers may share one. The two
    /// constructors in this crate always satisfy it; the check exists so a future map cannot
    /// silently collide with the state pointer or the host stack.
    pub fn is_supported(&self) -> bool {
        let mut seen = [false; 16];
        if let Some(sp) = self.sp_home {
            if !is_home_host(sp) || seen[sp.num() as usize] {
                return false;
            }
            seen[sp.num() as usize] = true;
        }
        for (_, host) in self.mapped() {
            if !is_home_host(host) || seen[host.num() as usize] {
                return false;
            }
            seen[host.num() as usize] = true;
        }
        true
    }
}

impl Default for RegisterMap {
    fn default() -> Self {
        RegisterMap::memory_only()
    }
}
