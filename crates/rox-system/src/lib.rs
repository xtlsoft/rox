// Device/serial helpers keep &mut receivers for a uniform call shape with the
// cooperative and host-thread backends; the borrow is sound and the lint is stylistic.
#![allow(clippy::needless_pass_by_ref_mut, clippy::unnecessary_mut_passed)]

//! Full-system mode: the S executor.
//!
//! This crate owns the machine, the Arm CPU model, stage-1 translation and the system-mode
//! execution loop. It runs small bare-metal AArch64 payloads and boots an arm64 Linux
//! `Image` through earlycon, SMP, GICv3 and arch_timer init; the current blocker for
//! userspace is documented under "Limits".
//!
//! # Machine map
//!
//! The map follows QEMU's `virt` machine (see [`memmap`] for the constants):
//!
//! | Region | Base | Size |
//! |--------|------|------|
//! | RAM | `0x4000_0000` | configurable, default 128 MiB |
//! | GICv3 distributor | `0x0800_0000` | 64 KiB |
//! | GICv3 redistributor | `0x080a_0000` | 984 KiB |
//! | GICv3 ITS | `0x0808_0000` | 128 KiB (PCIe MSI/MSI-X LPIs) |
//! | PL011 UART | `0x0900_0000` | 4 KiB |
//! | PL031 RTC | `0x0901_0000` | 4 KiB |
//! | virtio-mmio | `0x0a00_0000` | 32 x 512 B (slot 0: optional virtio-blk, slot 1: optional virtio-net, slot 2: optional virtio-9p, slot 3: optional virtio-console, slot 4: optional virtio-rng, slot 5: optional virtio-input keyboard, slot 6: optional virtio-input tablet) |
//! | PCIe MMIO | `0x0b00_0000` | 16 MiB BAR window (virtio-blk/net/9P over PCI) |
//! | PCIe ECAM | `0x0c00_0000` | 1 MiB config space (bus 0) |
//!
//! # What works
//!
//! - Loading a raw image at [`memmap::RAM_BASE`], a minimal AArch64 `ET_EXEC` ELF, or an
//!   arm64 Linux `Image` (header validation, `text_offset`, `image_size`, magic at 0x38).
//!   PE/EFI Images (`MZ`, `PE\0\0`) load at `RAM_BASE + 2 MiB` and enter at that base, matching
//!   QEMU; raw Images use `text_offset`.
//! - [`Machine::boot_image`]: load a kernel from a path, optionally an initrd, pass a command
//!   line, place the DTB at or above `RAM_BASE + 16 MiB`, describe the initrd in
//!   `/chosen`, set `x0 = DTB`, `pc = entry` and `sp = top of RAM`.
//! - Building a valid FDT in RAM describing `/memory`, `/cpus`, `/psci`, `/chosen`,
//!   `/soc/pl011`, `/soc/pl031`, all 32 virtio-mmio slots and a GICv3 node.
//! - Booting at EL1 with the MMU off or on.
//! - A polled or interrupt-driven PL011 console input path
//!   (`Machine::push_console_input`): host bytes wait until the guest enables RX, then feed
//!   the 16-byte FIFO as it drains, with `FR.RXFE/RXFF` and `RIS/MIS.RX` maintained and the
//!   line forwarded to the GIC as SPI 1 (INTID 33).
//! - Modern virtio-mmio transports in every slot (valid magic/version/device/vendor header,
//!   feature selection, split-virtqueue addressing, status handshake, interrupt
//!   status/ack). Slot 0 is a virtio-blk device (ID 2) backed by an optional host file,
//!   serviced by a split-virtqueue block request executor (`read`/`write`/`flush`/`get-id`)
//!   with guest RAM bounds checks; other slots report `DeviceID == 0`.
//! - Slot 1 can carry a virtio-net device (`Machine::attach_net`) with a 12-byte
//!   `virtio_net_hdr` (version-1 `virtio_net_hdr_mrg_rxbuf`), RX/TX split virtqueues, a
//!   config-space MAC/link status and a
//!   user-mode NAT backend: guest UDP datagrams and TCP connections to `10.0.2.2` are
//!   proxied to host loopback sockets (no raw sockets, no host interface changes). The
//!   backend is polled by the cooperative loop or by the host-thread device thread, and the
//!   FDT carries the attached MAC as `local-mac-address` on the net slot.
//! - Slot 2 can carry a virtio-9p (9P2000.L) file server (`Machine::attach_9p`) backed by
//!   a host directory. The request queue implements version, attach, walk, lopen, lcreate,
//!   read, write, getattr, setattr, readdir, fsync, clunk, readlink, mkdir, symlink, link,
//!   renameat, unlinkat, remove and statfs; every path is confined below the canonicalized
//!   share root and symlinks are only visible through readlink. The mount tag is exposed in
//!   the virtio config space and as `mount-tag` on the slot's FDT node.
//! - Slot 3 can carry a multiport virtio-console (`Machine::attach_console`) with one
//!   console port and a host byte-stream backend (`HostConsole::stdio` or in-memory). The
//!   device implements the `DEVICE_READY`/`PORT_ADD`/`PORT_READY`/`CONSOLE_PORT` control
//!   handshake, queues 0/1 for data and 2/3 for control, and caps host input until the guest
//!   posts receive buffers. Linux registers it as `hvc0`.
//! - Slot 4 can carry a virtio entropy device (`Machine::attach_rng`) over one request
//!   queue. A driver posts writable buffers and receives pseudo-random bytes; the stream is
//!   seeded from `/dev/urandom` and can be pinned for deterministic tests. Linux binds it
//!   as `/dev/hwrng` through `virtio_rng`.
//! - A real Alpine minirootfs on that disk: [`rootfs`] builds a 32 MiB ext4 image with
//!   `mke2fs -d` (no root, no loop mount), the kernel mounts it as `/dev/vda` and runs
//!   `/bin/sh` from the image. The gated `alpine_ext4_rootfs_boots_userspace` test reads
//!   `/etc/alpine-release` and the ext4 root mount from inside that shell.
//! - The **unmodified stock Alpine ISO initramfs** also boots that disk: `nlplug-findfs`
//!   coldplugs `/sys/bus` and `/sys/class`, autoloads `virtio_mmio`/`virtio_blk` from the
//!   OF modalias, mounts the ext4 root and `switch_root`s to `/bin/sh`. The gated
//!   `alpine_stock_initramfs_boots_ext4_rootfs` test asserts the mount and reads
//!   `/etc/alpine-release` from the disk. It takes ~2.4B instructions because the initramfs
//!   serializes ~170 queued `mdev` coldplug events ahead of the `vda` add event.
//! - Stage-1 EL1 translation: 4 KiB granule `TTBR0_EL1`/`TTBR1_EL1` walks, L0-L2 block and
//!   L3 page descriptors, `TCR_EL1` T0SZ/T1SZ/TG0/TG1/IPS/EPD, `MAIR_EL1` Device/Normal
//!   attributes, `SCTLR_EL1.M/A/C`, AP/XN/UXN/AF/SH, hardware AF updates, and a per-vCPU
//!   2-way 4 KiB/2 MiB/1 GiB TLB. `TLBI` operands are decoded: `VAE1`/`VALE1`/
//!   `VAAE1`/`VAALE1` drop one VA (optionally one ASID, optionally last-level only),
//!   `ASIDE1` drops one ASID's entries, `VMALLE1` flushes all, and the forms this EL1-only
//!   model does not implement (EL2/EL3 VMID forms, FEAT_TLBIRANGE, reserved encodings) take
//!   the conservative global fallback. ASIDs are tagged per entry; an ASID reused for a new
//!   TTBR base drops its old namespace.
//! - Executing through [`rox_interp`] against [`SystemMemory`]: translated or physical
//!   RAM/MMIO, no MMIO cache, RAM-only fetch, and Data/Instruction Aborts with synthesised
//!   `FAR_EL1`/`ESR_EL1`.
//! - A small system-register shim for `SCTLR_EL1`, `TTBR0/1_EL1`, `TCR_EL1`, `MAIR_EL1`,
//!   `CurrentEL`, `DAIF`, `MPIDR_EL1`, `CNTFRQ_EL0`, `CNTVCT_EL0`, `SPSel`, the
//!   architectural timer registers and the GICv3 ICC_* CPU interface.
//! - A PSCI-like `HVC`/`SMC` handler: `VERSION`, `CPU_SUSPEND`, `CPU_ON`, `CPU_OFF`,
//!   `AFFINITY_INFO`, `MIGRATE_INFO_*` and `FEATURES` are answered; `SYSTEM_OFF` and
//!   `SYSTEM_RESET` end the run. A secondary starts at the entry/context PSCI supplied.
//! - SMP: a vector of vCPU contexts (CpuState, EL/SP/PC, MPIDR, timer), deterministic
//!   one-instruction round-robin scheduling, per-CPU GIC redistributors/CPU interfaces with
//!   `ICC_SGI1R` IPI routing, a shared SPI distributor with `GICD_IROUTER`, a shared system
//!   counter and per-CPU stage-1 translation state over one coherent RAM image.
//! - A minimal GICv3 (distributor, per-CPU redistributor/CPU interface, PPI/SGI delivery),
//!   the physical and virtual generic timers, BRK/IRQ vector entry, and IRQ delivery through
//!   `VBAR_EL1` per vCPU.
//! - A GICv3 ITS at `0x0808_0000` with a command queue, device/collection/ITT maps,
//!   `GITS_TRANSLATER` doorbells and physical LPIs, plus MSI-X on every virtio-pci function.
//!   Linux binds virtio-pci with MSI-X through the ITS and falls back to INTx when the
//!   capability is hidden or MSI-X is not enabled.
//! - Basic EL0/EL1 transitions: banked SP_EL0/SP_EL1, ERET restoring SPSR/EL/PC, lower-EL
//!   SVC entry at `VBAR_EL1 + 0x400` (ESR EC=0x15), lower-EL IRQ entry at `+0x480`, and
//!   EL0 AP/UXN permission checks in the stage-1 walker.
//! - Synchronous Data/Instruction Abort entry: same-EL uses `VBAR_EL1 + 0x200`, lower-EL
//!   uses `+0x400`, with `ESR_EL1`/`FAR_EL1`/`ELR_EL1` and banked SP, so kernel page-fault
//!   handling and `ERET` work. IRQ entry publishes the new EL before the first vector fetch,
//!   so an IRQ taken from EL0 executes the EL1-only vector with EL1 permissions instead of
//!   faulting at a UXN page.
//!
//! # Limits
//!
//! - **MMU is 4 KiB granule only.** 16 KiB/64 KiB granules, TBI, MTE, PAN and the EL0/EL1
//!   permission split are not modelled; EL1 is the only executing level. ASIDs are used as
//!   TLB tags (16-bit) but a VMID namespace is not modelled: EL2/EL3 TLBI forms fall back to a
//!   whole-TLB flush.
//! - **GICv3 is minimal.** The ITS and LPIs are physical-only: no EL2 virtual interface, no
//!   GICv4 vPE/VLPI support, and LPI property/pending tables stay in guest RAM while the model
//!   keeps the architectural pending/active bits in host memory (LPI priority is the default
//!   0xa0 Linux programs). There is one distributor and up to four redistributor frames
//!   (128 KiB each) in the 984 KiB GICR window, so a four-vCPU machine uses 512 KiB of it.
//!   SGIs use the 16-bit `ICC_SGI1R_EL1` target list (Aff0 bits 0..3, matching how Linux
//!   addresses them) or IRM broadcast; SPIs use `GICD_IROUTER` affinity or IRM.
//! - **SMP is cooperative by default.** vCPUs run round-robin in one host thread, one
//!   instruction per slice; there are no memory-ordering races to model, and the system counter
//!   advances on retired instructions. The opt-in host-thread backend is described under
//!   "Host-thread execution" below; it runs one host thread per vCPU and beats the
//!   cooperative loop by about 2x on two vCPUs and 3-4x on four for compute guests. Both
//!   backends can run the opt-in system JIT (`ROX_SYSTEM_JIT=1`); the multi-vCPU cooperative
//!   JIT defaults to the interpreter's one-instruction scheduling quantum so its console and
//!   instruction order are identical.
//! - **SMP is capped at four vCPUs.** `MachineConfig::cpu_count` is validated to 1..=4; the
//!   affinities are consecutive MPIDR Aff0 values starting at `cpu_id`, and the boot CPU is
//!   entry 0 of the vector. Aff0 must fit in eight bits (`cpu_id + cpu_count <= 256`), and
//!   keeping Aff0 below 16 gives every vCPU a distinct SGI target-list bit. PSCI
//!   `CPU_ON`/`CPU_OFF` restart a secondary at a fresh entry/context and reset its
//!   redistributor/CPU interface; `CPU_SUSPEND` and deeper power states are reported
//!   unsupported. SPIs are shared; PPIs/SGIs are banked per CPU. RAM, devices, page tables
//!   and the system counter are shared. The TLB is per-vCPU and stage-1-only; there is no
//!   data/instruction cache model.
//! - **virtio-mmio is a small modern-transport model.** Version 1 (legacy page-based
//!   queues), indirect descriptors, event-index, multi-queue and non-block device types are
//!   not implemented; slot 0 serves one split request queue. The block backend is a flat host
//!   file, so it serves a whole ext4 image but not a partition table, discard/write-zeroes or
//!   multiple queues. `VIRTIO_BLK_F_SIZE_MAX`, `SEG_MAX`, `BLK_SIZE` and `FLUSH` are offered
//!   and the config space follows `struct virtio_blk_config` (blk_size at offset 20).
//! - **Exception entry covers BRK, IRQ, lower-EL SVC and Data/Instruction Aborts.** SVC
//!   from EL1, HLT and undefined instructions are still reported, not vectored. EL0 uses the
//!   EL0 view of stage-1 (TTBR0/T0SZ, `AP[1]`, UXN); PAN/UAO/CNP are not modelled.
//! - **Coldplug is interpreter-bound, not uevent-bound.** `nlplug-findfs` does receive the
//!   virtio-blk `add` uevent and autoloads the module, but its single-threaded `mdev` spawn
//!   queue is hundreds of coldplug events deep. On a 512 MiB, one-vCPU machine the `vda`
//!   event does not reach `searchdev` until ~2.3B instructions, which is why a budget below
//!   that looks like a uevent stall. `ROX_STOCK_DIAG`/the stock gate log the queue.
//!
//! # Host-thread execution
//!
//! [`machine::SmpExecution`] selects how vCPUs run on the host. The default remains
//! `Cooperative`: the deterministic round-robin loop in one thread, one instruction per
//! slice. Setting `ROX_SMP_PARALLEL=1` (or building a [`MachineConfig`] with
//! `SmpExecution::HostThreads`) runs one host thread per vCPU and executes guest
//! instructions **concurrently**. There is no global machine lock. The optional system JIT is
//! sharded: every vCPU has its own execution gate, translator/block map and code-cache shard,
//! so a dispatch never takes a machine-wide lock. Only TLBI, an SMC store or code-hitting
//! cache maintenance stops the world, and only long enough to bump the invalidation generation
//! and drop translated blocks.
//!
//! ## Split state
//!
//! | State | Type | Synchronisation |
//! |-------|------|-----------------|
//! | guest RAM | [`shared_ram::SharedRam`] | one mutex + one write generation per 4 KiB page |
//! | MMIO devices | `Mutex<MmioBus>` in [`SystemMemory`] | one bus mutex; devices stay `&mut self` |
//! | GIC | `Arc<Mutex<Gic>>` | unchanged from cooperative mode |
//! | stage-1 state and TLB (TTBR0/TTBR1/TCR/SCTLR/MAIR/EL) | per-vCPU [`CpuMemState`] | owned by the vCPU thread |
//! | translation invalidation | [SysMem](SystemMemory) control word + journal | one relaxed atomic per translation |
//! | exclusive monitor | [`GlobalMonitor`] | 64 address-hashed shards, one mutex each |
//! | system counter, retired count | `AtomicU64` | relaxed, folded once per quantum |
//! | PSCI power state, CPU_ON mailboxes | machine-owned `AtomicU64` per vCPU | release/acquire |
//! | console input, virtio queue progress | dedicated device thread | [`DeviceWakeup`] condvar |
//! | optional system JIT | [`jit::ThreadedJit`] | one execution gate + code-cache shard per vCPU; invalidation generation for TLBI/SMC |
//!
//! The cooperative loop uses the same per-vCPU memory views and the same global exclusive
//! monitor, so both backends share one memory model; only the scheduling differs.
//!
//! ## Safety argument
//!
//! The scoped threads borrow disjoint fields of [`Machine`]: the `cpus` vector is split into
//! one `&mut Vcpu` per worker, and every other piece of shared mutable state is reached
//! through a `Mutex` or an atomic. Guest RAM is only reachable through a page lock, the MMIO
//! bus only through the bus mutex, and the monitor only through its shards. The executor and
//! the machine contain no `unsafe`; the only `unsafe` surface is the opt-in system JIT's
//! code-cache entry thunk, whose lifetime contract is documented in [`jit`].
//!
//! ## Correctness properties
//!
//! - **Exclusive monitor.** `LDXR` records (physical address, size, page generations) in the
//!   machine-wide monitor; `STXR` re-checks those generations and performs the store in one
//!   page-locked critical section. A plain store by any vCPU bumps the page generation and
//!   breaks the reservation. This is stricter than the architecture (a store anywhere in the
//!   page kills a reservation) and `STXR` may fail spuriously, both of which are allowed.
//! - **LSE atomics** are one page-locked read-modify-write, so concurrent `LDADD`/`SWP`/`CAS`
//!   cannot lose an update. Atomics to MMIO fault (they are only supported on RAM).
//! - **Per-vCPU MMU and TLB.** Each vCPU translates through its own `CpuMemState`; two vCPUs
//!   can run different processes at different exception levels at the same time. A 2-way
//!   set-associative TLB caches 4 KiB pages and 2 MiB/1 GiB blocks, tagged by TTBR (base plus
//!   ASID), TTBR selector and EL. A hit takes no page-table lock and no store; a miss walks
//!   the tables under the per-page RAM locks. **Precise invalidation:** each vCPU compares one
//!   machine control word (epoch in the high 32 bits, invalidation sequence in the low 32)
//!   before a translation; a whole-TLB `TLBI` advances the epoch and a `VAE1`/`ASIDE1`
//!   appends a record to a 64-entry journal that every vCPU replays, dropping only the
//!   matching entries. A lagging vCPU whose record was overwritten conservatively flushes its
//!   whole TLB. ASIDs are part of the tag and an ASID reassigned to a new TTBR base drops its
//!   old entries (the rollover case). Tables changed without a `TLBI` stay invisible, as the
//!   architecture allows.
//! - **Instruction fetch** uses a one-page per-vCPU cache validated by the page's write
//!   generation. A store to a code page invalidates it, so self-modifying code stays visible.
//! - **Timer/counter.** The system counter is atomic and folded once per vCPU quantum, so
//!   `CNTVCT_EL0` is coherent to within a quantum (64 instructions by default); each vCPU's
//!   comparator is its own.
//! - **Interrupts** are sampled from the GIC every 64 instructions per vCPU in host-thread
//!   mode (the GIC mutex is not on the per-instruction path).
//! - **Device polling** in host-thread mode runs on its own thread, woken by guest MMIO
//!   writes through `DeviceWakeup` with a 200 us fallback. It is independent of CPU 0: a
//!   powered-off or spinning boot vCPU cannot delay console input or virtio completion.
//!   Cooperative mode keeps its deterministic 64-instruction poll at the loop head.
//!
//! ## Measurements
//!
//! `cargo run -p rox-system --example smp_bench` runs bare-metal SMP payloads from
//! [`workload`] under both backends and reports wall time, host CPU time, utilization and
//! retired instructions/second. On the reference 20-core WSL host (dev profile, 1,000,000
//! iterations per vCPU, best of three runs):
//!
//! | guest | vCPUs | cooperative | host threads | speedup | cores used |
//! |-------|-------|-------------|--------------|---------|------------|
//! | ALU only | 2 | 0.123 s | 0.059 s | 2.10x | 1.0 -> 2.0 |
//! | ALU only | 4 | 0.249 s | 0.069 s | 3.61x | 1.0 -> 3.9 |
//! | load/add/store counter | 2 | 0.301 s | 0.147 s | 2.05x | 1.0 -> 2.0 |
//! | load/add/store counter | 4 | 0.718 s | 0.246 s | 2.92x | 1.0 -> 3.6 |
//! | LDAXR/STLXR counter | 2 | 0.379 s | 0.246 s | 1.54x | 1.0 -> 2.0 |
//! | LDAXR/STLXR counter | 4 | 0.806 s | 0.382 s | 2.11x | 1.0 -> 3.8 |
//! | LDAXR/STLXR counter | 4 | 0.806 s | 0.382 s | 2.11x | 1.0 -> 3.8 |
//! | one shared counter, LL/SC (100k) | 2 | 0.038 s | 0.084 s | 0.46x | 1.0 -> 2.0 |
//! | stage-1 MMU, 4 KiB pages, 300k | 2 | 0.088 s | 0.044 s | 2.00x | 1.0 -> 2.1 |
//! | stage-1 MMU, 4 KiB pages, 300k | 4 | 0.205 s | 0.080 s | 2.56x | 1.0 -> 3.5 |
//!
//! The shared-counter row is the expected exception: every vCPU contends for one cache line, so
//! the parallel backend can only add overhead. All other guests scale linearly (2 vCPUs) or
//! near-linearly (4 vCPUs); the 4-vCPU gap is the boot vCPU's completion wait plus quantum
//! granularity.
//!
//! **Per-vCPU TLB.** The MMU rows use [`workload::MmuComputeGuest`]: code and tables through
//! a 1 GiB identity block, the hot counter through a 4 KiB stage-1 page, 300,000 iterations
//! per vCPU. Before the TLB (same harness, walks on every access) the 2-vCPU numbers were
//! 0.234 s cooperative / 0.114 s host threads and the 4-vCPU numbers 0.496 s / 0.140 s, so
//! the TLB is 2.7x on 2 vCPUs and 2.5x/1.8x on 4 (cooperative/host threads). The parallel
//! speedup over cooperative falls from 3.55x to about 2.5x at 4 vCPUs because cooperative
//! gains more wall time; absolute host-thread throughput still improves (44 -> 80+ MIPS).
//! The 2-way layout leaves this guest's hit rate at 99.9999% (three hot leaves, no
//! conflicts); its benefit shows up on the larger Linux working set below.
//!
//! **Linux boot.** With the same 2-vCPU Image and a 150,000,000-instruction budget (the
//! point where both vCPUs are online), wall time was 16.8 s -> 8.1 s cooperative (2.1x) and
//! 14.1 s -> 4.3-5.3 s host-threaded. The cooperative boot stays bit-identical run to run;
//! host-threaded boots differ in console interleaving and per-vCPU PCs as before.
//!
//! **System JIT.** The opt-in T1 dispatcher boots the same 150M-instruction Image at 1, 2 and
//! 4 cooperative vCPUs. With the default one-instruction scheduler quantum the multi-vCPU JIT
//! retires the interpreter's exact instruction stream and prints an identical normalized
//! console: after the PRFM/DAIF and exclusive slices 2 vCPUs measure 8.55 s -> 6.39 s and
//! 4 vCPUs 7.65 s -> 6.67 s, while 1 vCPU keeps chaining at 11.30 s -> 1.80 s (6.3x). The
//! `ROX_SYSTEM_JIT_FREE_CHAIN=1` kill switch restores chaining and measures
//! 1.79 s / 2.02 s at 2/4 vCPUs, but its console interleaving differs (105 vs 94 and 103 vs
//! 102 lines). See [`jit`] for the full table. On the host-thread backend the JIT keeps the
//! chained schedule with one execution gate and one code-cache shard per vCPU; at 150M
//! instructions the sharded dispatcher measures 2 vCPUs 4.73 s -> 3.65-3.77 s and 4 vCPUs
//! 4.76 s -> 3.77-3.84 s. The previous single-mutex dispatcher was 4.24 s -> 3.91 s and
//! 4.23 s -> 3.76 s on a faster host (1.08x/1.12x); the sharded version is 1.28x/1.24x.
//!
//! **Precise TLBI.** Each vCPU compares one machine control word before a translation: the
//! high 32 bits are the global epoch, the low 32 the fine-grained invalidation sequence.
//! TLBI VAE1/VALE1/VAAE1/VAALE1/ASIDE1 append a record to a 64-entry journal and only the
//! matching cached entries are dropped; VMALLE1 (and any range/EL2/EL3 form this EL1-only
//! model does not decode) advances the epoch. The TLB is 2-way by 128 sets (256 entries of
//! 40 bytes, about 10 KiB per vCPU), and a hit performs one relaxed atomic load, one direct
//! lookup and no replacement or LRU store.
//!
//! The 150M boot issues 630 VA-scoped and only 8 whole-TLB invalidations. Its TLB hit rate
//! rose from 99.8048% to 99.9666% cooperative (99.8149% -> 99.9685% host-threaded) and table
//! walks fell from 403,244 to 69,091 (-82.9%); at 50M the figures are 99.8712% -> 99.9496%
//! and 97,621 -> 38,235 walks. The precise version is *faster* than HEAD on this workload:
//! 8.25 s -> 7.93 s cooperative and 4.77 s -> 4.67 s host-threaded at 150M, 1.92 s -> 1.83 s
//! and 1.65 s -> 1.60 s at 50M (median of four interleaved runs each).
//!
//! On the MMU-on compute guest the fast path is within noise of HEAD: the 3,000,000-iteration
//! medians are 0.858 s -> 0.861 s (2 vCPU cooperative), 1.939 s -> 1.923 s (4 vCPU
//! cooperative) and 0.690 s -> 0.695 s (4 vCPU host-threaded), while the host instruction
//! count for the 2+4-vCPU run is 8.5149G -> 8.5024G (-0.15%). Two source-level changes paid
//! for the bookkeeping: the cached entry stores the attribute set directly (no branchy
//! unpack on a hit), and the alignment check tests the address before size.is_power_of_two,
//! which otherwise lowers to a software popcount.
//!
//! The first host-thread implementation (commit f1f63ec) was *slower* than cooperative mode
//! (0.79-0.86x on the same payloads) because every vCPU thread serialized on a single machine
//! mutex and because `ArmCpu::step_inner` read several `ROX_*` diagnostic variables from the
//! process environment per instruction - `std::env` is protected by a process-global lock, so
//! two vCPUs contended on it on every instruction. Sampling those switches once per vCPU and
//! caching one instruction page per vCPU (generation-validated) is what turned the numbers
//! around.
//!
//! **Nondeterminism is inherent.** Host scheduling decides which store lands first, so
//! per-vCPU PCs, cycle counts and even console interleavings differ between runs. The
//! cooperative loop remains the reproducible mode and the default. The gated
//! `parallel_host_threads_linux_boot_smoke` test (`ROX_SMP_PARALLEL_LINUX=1`) boots the real
//! kernel on the host-thread backend; it is not reproducible and not part of the default
//! gate. The cooperative backend is covered by the ungated Linux boot tests and remains the
//! default selection.
//!
//! ## Remaining gaps
//!
//! - **TLBI coverage.** EL1 stage-1 VAE1/VALE1/VAAE1/VAALE1/ASIDE1/VMALLE1 are decoded,
//!   but the EL2/EL3 VMID forms (IPAS2*, VMALLS12E1*, ALLE2/3*), the FEAT_TLBIRANGE RV*
//!   forms and reserved encodings flush the whole TLB. A guest that relies on a range
//!   invalidation on a large mapping therefore pays a global flush; Linux's flush_tlb_range
//!   on this kernel issues per-page VALE1/VAAE1 instead, which is why the boot sees 630
//!   precise flushes and only 8 global ones. The journal sequence is 32 bits wide (it shares
//!   the control word with the 32-bit epoch), so the model assumes fewer than 2^32
//!   fine-grained invalidations between observations; a vCPU that falls a full ring behind
//!   does a conservative whole-TLB flush.
//! - **No cache model.** Instruction visibility relies on the page write generation, not on
//!   architecturally modelled I-cache/D-cache maintenance.
//! - **One monitor shard per page group.** Reservations for addresses that hash to the same
//!   shard serialize; the hash is the page number modulo 64.
//! - **Linux boot under host threads is nondeterministic.** The gated smoke test passes and
//!   is faster than the cooperative boot, but the console prefix, per-vCPU PCs and timer
//!   calibration differ between runs; use cooperative mode for reproducible boots.
//! - **The host-thread system JIT serialises its dispatcher.** Translation, chain patches,
//!   block publication and cache recycling take one mutex for at most a quantum, so guest
//!   execution is concurrent but only one vCPU at a time is inside translated code. The
//!   interpreter fallback and other vCPUs keep running. Removing the mutex needs a
//!   per-vCPU execution gate and a stop-the-world invalidation protocol; the current slice
//!   deliberately chooses coherence first.
//! - **Quantum 1 keeps the multi-vCPU JIT dispatch-bound.** With `ROX_SMP_QUANTUM=1` every
//!   guest instruction pays a dispatch (about 10 s for the 150M boot at 2/4 vCPUs, against
//!   0.77/0.87 s at the default 1024). Both are deterministic and JIT/interpreter-exact; they
//!   simply schedule differently. `ROX_SYSTEM_JIT_FREE_CHAIN=1` is the unbounded throughput
//!   mode and does not claim equality.
//! - **Four-vCPU cap.** TTBR ASIDs tag TLB entries and ASID reuse is tracked per vCPU, but
//!   there is no VMID namespace (the EL2 forms fall back to a global flush) and guest ASID
//!   allocation is not enforced.
//!
//! # Diagnostics
//!
//! Long boots are traced with environment variables:
//!
//! - `ROX_SMP_PARALLEL=1`: select the experimental host-thread vCPU backend (see above).
//! - `ROX_SMP_PARALLEL_QUANTUM=N`: instructions per machine-lock acquisition in that backend
//!   (default `DEFAULT_PARALLEL_QUANTUM`, 1024).
//! - `ROX_SYSTEM_JIT=1`: enable the system T1 dispatcher on either backend.
//! - `ROX_SYSTEM_JIT_FREE_CHAIN=1`: keep chaining on a multi-vCPU cooperative machine (the
//!   measurement kill switch); the console then interleaves differently from the interpreter.
//! - `ROX_SMP_QUANTUM=N`: cooperative scheduler quantum (default 1024): a vCPU keeps the
//!   machine for at least N instructions, until its next taken branch or `WFI`/`WFE`, and
//!   devices are polled at turn starts; the interpreter and the system JIT follow the same
//!   schedule at every value (see [`jit`]). `ROX_SMP_QUANTUM=1` restores the original
//!   per-instruction round-robin with a device poll every 64 instructions.
//! - `ROX_SYSTEM_JIT_NO_NATIVE=1`: route every system memory access through the
//!   single-instruction interpreter helper instead of the native MMU template.
//! - `ROX_SYSTEM_JIT_CACHE_MB=N`: system-JIT code-cache size in MiB (default 128).
//! - `ROX_SYSTEM_JIT_REFUSALS=1`: print why T1 refused blocks.
//! - `ROX_SYSTEM_JIT_WORDS=1`: split the unallocated-encoding fallbacks by raw word, so a boot
//!   says which encoding family to implement next.
//! - `ROX_ONLINE_TRACE=1`: log the retired-instruction index at which a secondary is committed.
//! - `ROX_BOOT_DIAG`: dump the console tail and MMU/TTBR state when a boot test finishes.
//! - `ROX_ABORT_TRACE`: log each Data/Instruction Abort entry (first 200, then every 100k)
//!   with PC, ESR/FAR, EC/FSC/WnR, TTBR0/TTBR1/TCR, SP/SP_EL0/SP_EL1 and the faulting word;
//!   repeated same-PC aborts are counted and a 16-entry ring is dumped at the watchdog.
//! - `ROX_PC_HIST`: sample the PC page every 4096 retired instructions and print the hottest
//!   pages when the budget runs out.
//! - `ROX_STALL_STEPS=N`: stop N instructions after the last lower-EL abort, for a boot that
//!   never returns to EL0.
//! - `ROX_EL0_TRACE`, `ROX_ELR_TRACE`, `ROX_PT_DUMP` and `ROX_IRQ_TRACE` remain available.
//!
//! # Console input
//!
//! ```ignore
//! machine.push_console_input(b"echo hello\npoweroff -f\n");
//! let outcome = machine.run(1_000_000_000);
//! ```
//!
//! Bytes are queued on the host and only enter the PL011 RX FIFO once the guest sets
//! `CR.UARTEN|CR.RXE`; this lets a frontend type before the tty is open. The machine polls
//! devices every 64 retired instructions, so interactive latency is negligible relative to
//! any boot budget.
//!
//! # Next step
//!
//! The real Alpine rootfs boots from virtio-blk/ext4 with both the custom and the stock
//! initramfs. The next system-mode work is broader device coverage (network, partitions,
//! more virtio types) and the remaining MMU/GIC limits above; the empty-disk path still
//! reaches the initramfs emergency shell. The stock gate's ~20 minute wall clock is
//! interpreter cost in the initramfs's serialized coldplug; shortening it needs a faster
//! CPU backend or a way to let `nlplug-findfs` run its `mdev` queue in parallel, not another
//! uevent path.

extern crate alloc;

pub mod acpi;
pub mod acpi_fw;
pub mod cpu;
pub mod elf;
mod exclusive;
pub mod fdt;
pub mod fw_cfg;
pub mod gic;
pub mod image;
pub mod its;
mod jit;
#[cfg(test)]
mod jit_tests;
pub mod kernel;
pub mod machine;
pub mod memmap;
pub mod memory;
pub mod mmu;
pub mod nvme;
mod pcidev;
pub mod tpm;
pub mod usb;
pub mod xhci;
pub mod pflash;
pub mod rootfs;
mod shared_ram;
pub mod sysreg;
pub mod trap;
mod virtio_9p;
mod virtio_balloon;
mod virtio_blk;
mod virtio_console;
mod virtio_input;
pub mod virtio_net;
mod virtio_rng;
pub mod vnc;
pub mod workload;

pub use acpi::{
    ACPI_ENV, AcpiPlatformConfig, AcpiTableAddresses, IORT_SIGNATURE, MADT_SIGNATURE,
    MCFG_SIGNATURE, PcieAcpiTables, RSDP_SIGNATURE, XSDT_SIGNATURE, acpi_requested,
    pcie_acpi_tables,
};
pub use cpu::ArmCpu;
pub use elf::{ElfError, ElfImage, ElfSegment};
pub use exclusive::{GlobalMonitor, SharedExclusiveMonitor};
pub use fdt::{
    DEFAULT_CMDLINE, FdtWriter, virt_dtb, virt_dtb_smp, virt_dtb_smp_net, virt_dtb_with,
};
pub use gic::{GICR_FRAME_SIZE, Gic, GicDistributor, GicRedistributor, SharedGic};
pub use image::{
    DEFAULT_TEXT_OFFSET, IMAGE_HEADER_SIZE, IMAGE_MAGIC, ImageError, ImageHeader, PE_LOAD_OFFSET,
    is_pe_image,
};
pub use its::{GITS_SIZE, GITS_TRANSLATER, Its, ItsStats};
pub use jit::{JitFallback, SystemJitStats};
pub use machine::{
    BootError, BootInfo, DEFAULT_COOPERATIVE_QUANTUM, DEFAULT_IMAGE_CMDLINE,
    DEFAULT_PARALLEL_QUANTUM, FirmwareConfig, LoadError, MAX_VCPUS, Machine, MachineConfig,
    MachineError, PSCI_AFFINITY_INFO, PSCI_CPU_OFF, PSCI_CPU_ON, PSCI_CPU_SUSPEND, PSCI_FEATURES,
    PSCI_MIGRATE_INFO_TYPE, PSCI_MIGRATE_INFO_UP_CPU, PSCI_SYSTEM_OFF, PSCI_SYSTEM_RESET,
    PSCI_VERSION, PSCI_VERSION_1_1, RamfbConfig, SmpExecution, Vcpu, VcpuState, VirtioBus,
};
pub use memmap::{
    DEFAULT_RAM_SIZE, DTB_RESERVE, GICD_BASE, GICD_SIZE, GICR_BASE, GICR_SIZE, IMAGE_DTB_OFFSET,
    IMAGE_TEXT_OFFSET, MIN_RAM_SIZE, PCI_ECAM_BASE, PCI_ECAM_SIZE, PCI_INTX_INTID_BASE,
    PCI_INTX_IRQ_BASE, PCI_MMIO_BASE, PCI_MMIO_SIZE, PCI_WINDOW_SIZE, PL011_BASE, PL011_INTID,
    PL011_SIZE, PL031_BASE, PL031_SIZE, RAM_BASE, VIRTIO_BALLOON_SLOT, VIRTIO_INPUT_KEYBOARD_SLOT,
    VIRTIO_INPUT_TABLET_SLOT, VIRTIO_INTID_BASE, VIRTIO_MMIO_BASE, VIRTIO_MMIO_COUNT,
    VIRTIO_MMIO_STRIDE, VIRTIO_MMIO_WINDOW_SIZE,
};
pub use memory::{CpuMemState, CpuMemory, DeviceWakeup, SystemMemory, TlbInvalidationStats};
pub use mmu::{
    Access, FaultKind, MemoryAttributes, Mmu, MmuConfig, MmuFault, Tlb, TlbInvalidate, Translation,
};
pub use rootfs::{
    DEFAULT_EXT4_IMAGE_SIZE, DEFAULT_EXT4_UUID, EXT4_BLOCK_SIZE, Ext4Image, Ext4ImageSpec,
    MIN_EXT4_IMAGE_SIZE, build_ext4_image, directory_size, verify_ext4_image,
};
pub use shared_ram::{RAM_PAGE_SHIFT as RAM_LOCK_PAGE_SHIFT, SharedRam};
pub use sysreg::{DEFAULT_CNTFRQ, MAIR_EL1, SysRegFile, TTBR1_EL1};
pub use trap::{ExitReason, RunOutcome, SystemTrap};
pub use virtio_9p::NinepStats;
pub use virtio_balloon::{BALLOON_PAGE_SIZE, BalloonStats, VirtioBalloon};
pub use virtio_console::{ConsoleStats, HostConsole};
pub use virtio_input::{
    ABS_PRESSURE, ABS_X, ABS_Y, BTN_LEFT, BTN_RIGHT, BTN_TOUCH, EV_ABS, EV_KEY, EV_LED, EV_MSC,
    EV_REL, EV_SYN, InputEvent, InputStats, KEY_A, KEY_B, KEY_BACKSPACE, KEY_ENTER, KEY_ESC,
    KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_SPACE, KEY_TAB, LED_CAPSL, LED_NUML, REL_WHEEL, REL_X, REL_Y,
    SYN_REPORT, VirtioInput,
};
pub use virtio_net::{HostNetwork, NetConfig, NetStats};
pub use virtio_rng::{RngStats, VirtioRng};
pub use workload::{ComputeGuest, MmuComputeGuest, compute_image, mmu_compute_image, mmu_image};
