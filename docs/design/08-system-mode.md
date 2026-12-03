# 08 — Full-system mode and the hypervisor-neutral layer

Detail and rationale: [research memo](../research/design-memo.md) §10.

## 1. Two executors behind one vCPU abstraction

| Executor | Where the DBT runs | Guest memory access | Expected speed |
|---|---|---|---|
| **S** (softmmu) | ordinary host process, one thread per vCPU | inline software TLB (~7 uops + 2 loads + a branch) | 2–3× QEMU TCG; 30–50% of rox user mode |
| **V** (virtualisation-assisted, Captive-style) | ring 0 of an x86-64 VM (KVM/WHP/HVF) as a unikernel (`rox-vmrt`) | plain x86 memory operands; x86 page tables shadow the guest's stage-1 tables | close to rox user mode |

* S is the portable fallback for hosts with no hypervisor, CI and restricted environments. It is
  also the first thing that boots a kernel. V is the performance design. The default is V when a
  hypervisor is available, otherwise S.
* Captive (Spink, Wagstaff, Franke: TACO'16, USENIX ATC'19) measured 2.2× (SPECint) and 6.5×
  (SPECfp) over QEMU for Armv8 guests on x86 using this architecture.
* **Consequence to accept on day one**: the DBT core (`rox-a64`, `rox-sem`, `rox-t1`, `rox-t2`,
  `rox-cache`, `rox-runtime`) is `no_std + alloc` behind a small platform trait. The same code
  runs as a Linux user-mode process, a softmmu process, and on bare metal in ring 0. Retrofitting
  this later would be a rewrite.

## 2. The VA-width problem (first-order for V)

An AArch64 guest has **two 48-bit regions** (TTBR0 low, TTBR1 high): 49 bits of VA. 4-level x86
paging has 48 bits in total. A VA_BITS=48 arm64 Linux uses all four 47-bit quarters, so identity
mapping is impossible on a 4-level host. The options:

1. **LA57 hosts** (5-level paging: Intel server Ice Lake+, AMD Zen 4+, still to be verified; *not*
   the dev box): both regions map at identity, and the runtime sits in an unused slice. Zero cost.
2. **4-level host + guest kernel built with VA_BITS ≤ 47** (4K/39-bit as Android GKI, or 16K/47):
   identity, zero cost. rox ships and recommends such a config as the "fast" guest kernel. This is
   the practical fast path on client CPUs, including the dev box.
3. **4-level host + generic VA_BITS=48 guest**: separate shadow roots for the EL0 and EL1 views,
   each folding its 48-bit region with `sext48(va)` (2 flag-free uops per access). EL1 access to
   user memory goes through helpers. Advertising MOPS makes kernel usercopy a few `CPY*`
   instructions, and LDTR/STTR get explicit checks.

The user docs state which mode each host + guest combination gets.

## 3. V-mode design

* **Shadow page tables are a TLB, not a mirror.** Arm requires TLBI after changing a live
  mapping, so guest page tables are never write-protected. Shadow PTEs are filled lazily by the
  in-VM `#PF` handler (walk guest stage 1, install the x86 PTE, about 200–400 cycles, no VM exit)
  and dropped on TLBI (`invlpg`/`invpcid`). TLBI…IS variants broadcast with in-VM IPIs.
* **ASID → PCID**: an LRU of shadow roots keyed by (TTBR0/ASID, TCR, SCTLR.M, view). A guest
  context switch is `mov cr3` with PCID and no flush. Global kernel mappings live in a shared
  upper subtree. VMID only matters once EL2 is emulated (later).
* **EL0 in ring 3, EL1 and the runtime in ring 0.** EL0-accessible pages are U=1, so the CPU
  enforces the guest's user/kernel split and protects the runtime from EL0 code. Guest `svc` is a
  host `syscall` into the runtime's entry stub, and `eret` to EL0 is `sysretq`/`iretq`.
  **Arm PAN ↔ x86 SMAP** (`msr pan` → `stac/clac`). UXN/PXN are checked at translation time.
  AF/dirty bits are handled by fill-on-access and read-only-until-written.
* Translated EL1 code can corrupt the runtime (same ring). That breaks the emulation but not the
  host: **EPT is the security boundary**, which is a genuine advantage over an in-process JIT.
* **Hot device paths stay inside the VM**: the GICv3 CPU interface (ICC_* sysregs), distributor
  and redistributor state, the generic timer (via LAPIC TSC-deadline), `cntvct_el0` as inline
  scaled `rdtsc`, SGIs as x2APIC IPIs, and WFI as `hlt`. VM exits then come only from real device
  I/O, which virtio batches. This matters a lot under nested virtualisation (the dev box under
  WSL2), where every exit is about 10× dearer.
* Interrupts are delivered at safepoints (01 §6). Exception entry/return, sysreg side effects and
  MMIO emulation are runtime calls, not exits. FP invalid traps, first-fault fix-ups and poll
  faults cost about 100–300 cycles in-VM instead of 1–5 µs as signals.
* Hot system-register accesses (`mrs tpidr_el0`, `cntvct_el0`, `msr daif`) are always inline,
  never helper calls.

## 4. S-mode design

* Per-vCPU direct-mapped TLB with separate read/write/exec tags and a host addend (1–2k entries
  plus a victim TLB). **Four ASID-tagged TLB sets**, so a guest context switch is a pointer swap.
* T2 amortises the cost: one TLB check per (base register, page) per region, hoisted checks for
  SP-relative accesses, and combined checks for LDP/STP.
* GIC, timer, PSCI and devices are shared with V through the platform trait.

## 5. `rox-hv`: the hypervisor-neutral boundary

The guest of the host hypervisor is always *x86* (`rox-vmrt`), so the interface is the
lowest common denominator for running a long-mode x86 VM:

```rust
pub trait Hypervisor { type Vm: Vm; fn caps(&self) -> HvCaps; fn create_vm(&self, c: &VmConfig) -> Result<Self::Vm>; }
pub trait Vm {
    type Vcpu: Vcpu;
    unsafe fn map(&self, gpa: u64, host: *mut u8, len: usize, prot: Prot) -> Result<()>;
    fn unmap(&self, gpa: u64, len: usize) -> Result<()>;
    fn create_vcpu(&self, id: u32) -> Result<Self::Vcpu>;
}
pub trait Vcpu {
    fn set_boot_state(&mut self, s: &X86BootState) -> Result<()>;
    fn run(&mut self) -> Result<VmExit>;   // Hypercall | Io | Mmio | Halt | Shutdown
    fn kick(&self);
}
```

* Backends: **KVM** (`kvm-ioctls`), **WHP** (`windows` crate), **HVF** (Intel Macs, lowest
  priority because the platform is shrinking). Differences such as in-kernel LAPIC,
  ioeventfd/irqfd and exit cost are isolated in the shim.
* `rox-vmrt` talks to the outside only through a paravirtual interface of about 10 calls
  (console, device kick, shutdown, balloon, clock).

## 6. Machine and devices

* **Mimic QEMU's `virt` machine** (same memory map and DT bindings: PL011, PL031, GICv3,
  virtio-mmio, generic ECAM PCIe, PSCI, fw_cfg only for UEFI). Existing kernels,
  initramfs, EDK2/U-Boot, and **QEMU itself as a differential reference** then work unchanged.
  The DTB is built with `vm-fdt`. Start with direct kernel boot (Image + DTB + initrd, EL1, MMU
  off).
* GICv3 without ITS at first (MSIs via MBI or virtio-mmio). No EL2 and no GIC virtualisation
  interface at first.
* **Devices are reused through vhost-user rather than written.** rox implements the virtio
  transports and a vhost-user frontend (rust-vmm `vhost`, `virtio-queue`, `vm-memory` with
  memfd-backed RAM). Backends come from the ecosystem: virtiofsd, qemu-storage-daemon or SPDK
  (block), passt (user networking), rust-vmm `vhost-device-*` (rng, sound, input, gpu, vsock). On
  non-Linux hosts, in-process block/net/console/rng sit behind the same `VirtioDevice` trait.
* **QEMU is never linked into rox** (unstable internals, GPL coupling). QEMU's vfio-user is an
  optional bridge for exotic devices, and its maturity still needs checking.
* Snapshot/restore of `CpuState` and device state is designed early. "Booted to login" snapshots
  are the fixtures for system-mode differential tests and benchmarks.

## 7. Role of QEMU during development

* `qemu-aarch64` is a second-opinion oracle for user-mode differential tests (09).
* `qemu-system-aarch64 -M virt` is the boot reference and **lockstep partner**: compare CPU state
  per block through a TCG plugin or gdbstub to find the first divergence when a kernel fails to
  boot.
* QEMU-ecosystem vhost-user daemons provide devices.
