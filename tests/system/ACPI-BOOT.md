# ACPI boot on rox: the documented blocker

Status: the ACPI description stays **table-only and opt-in** (`ROX_ACPI=1`); the boot path
is the device tree, which is what boots Linux on rox. This note records the attempt to boot
Linux through ACPI, the exact failure, and what a real fix would require.

## What was tried

Two bounded Linux boots with Alpine's 6.6.142 `linux-virt` kernel, a busybox initramfs and a
256 MiB rox machine. The ACPI tables were placed in guest RAM and handed over with
`acpi=force acpi_rsdp=<address>` (arm64 has no RSDP discovery path without EFI; `acpi_rsdp=`
is the `CONFIG_KEXEC` early parameter that lets us point the kernel at our RSDP anyway).

1. **The opt-in tables only** (MADT, IORT, MCFG, from `crates/rox-system/src/acpi.rs`).
2. **A complete platform description**: the same tables plus a hardware-reduced FADT (PSCI
   over HVC), a GTDT with the four timer GSIVs and a DSDT, i.e. what a real ACPI platform
   would carry.

Each configuration was booted twice; the transcript below is identical between runs. The
second configuration is the one encoded by the ignored test
`machine::tests::linux_acpi_boot_probe_documents_the_efi_blocker`, which runs the handoff
under a 180 s wall bound and aborts after 30 s without console progress
(`cargo test -p rox-system --lib linux_acpi_boot_probe_documents_the_efi_blocker --
--ignored --nocapture`, about 47 s and 320 M steps with the system JIT on this host).

## Attempt 1: the opt-in tables alone

Linux parses the tables and then stops because the mandatory FADT is missing:

```
ACPI: RSDP 0x0000000044008000 000024 (v02 ROX   )
ACPI: XSDT 0x0000000044000000 00003C (v01 ROX    ROXPCIE  00000001 ROX  00000001)
ACPI: APIC 0x0000000044001000 0000B8 (v04 ROX    ROXAPIC  00000001 ROX  00000001)
ACPI: IORT 0x0000000044002000 000080 (v03 ROX    ROXIORT  00000001 ROX  00000001)
ACPI: MCFG 0x0000000044003000 00003C (v01 ROX    ROXPCIE  00000001 ROX  00000001)
ACPI: Failed to get FADT table, AE_NOT_FOUND
ACPI: Failed to init ACPI tables
psci: is not implemented in ACPI.
...
timer_probe: no matching timers found
Kernel panic - not syncing: Unable to initialise architected timer.
```

Because `acpi=force` keeps ACPI enabled even when table initialisation fails,
`time_init()` takes the ACPI timer path and finds no GTDT. `time_init()` runs before
`acpi_early_init()` (`init/main.c`), so the panic happens before the EFI-only table mapping
is even reached. Adding a FADT and a GTDT is therefore necessary to see the real wall.

## Attempt 2: the complete table set

With a FADT, GTDT and DSDT in the XSDT, the kernel adopts PSCI and the timer GSIVs from
ACPI and reaches the mapper:

```
efi: UEFI not found.
ACPI: RSDP 0x0000000044007000 000024 (v02 ROX   )
ACPI: XSDT 0x0000000044000000 000054 (v01 ROX    ROXPCIE  00000001 ROX  00000001)
ACPI: APIC 0x0000000044001000 0000B8 (v04 ROX    ROXAPIC  00000001 ROX  00000001)
ACPI: IORT 0x0000000044002000 000080 (v03 ROX    ROXIORT  00000001 ROX  00000001)
ACPI: MCFG 0x0000000044003000 00003C (v01 ROX    ROXPCIE  00000001 ROX  00000001)
ACPI: FACP 0x0000000044004000 000114 (v06 ROX    ROXFADT  00000001 ROX  00000001)
ACPI: DSDT 0x0000000044006000 000024 (v02 ROX    ROXDSDT  00000001 ROX  00000001)
ACPI: GTDT 0x0000000044005000 000060 (v02 ROX    ROXGTDT  00000001 ROX  00000001)
...
psci: probing for conduit method from ACPI.
psci: PSCIv1.1 detected in firmware.
psci: SMC Calling Convention v1.0
...
ACPI: Core revision 20230628
WARNING: CPU: 0 PID: 0 at arch/arm64/kernel/acpi.c:275 acpi_os_ioremap+0x234/0x304
...
 acpi_os_ioremap+0x234/0x304
 acpi_os_map_iomem+0xc0/0x1cc
 acpi_os_map_memory+0x24/0x40
 acpi_tb_verify_temp_table+0x194/0x2f4
 acpi_reallocate_root_table+0x27c/0x3b0
 acpi_early_init+0xdc/0x168
 start_kernel+0x4b8/0x688
...
ACPI Error: AE_NO_ACPI_TABLES, While loading namespace from ACPI tables (20230628/tbxfload-68)
ACPI: Interpreter enabled
ACPI: Using GIC for interrupt routing
...
pnp: PnP ACPI init
pnp: PnP ACPI: found 0 devices
...
Warning: unable to open an initial console.
Freeing unused kernel memory: 3264K
Run /init as init process
ROX_ACPI_INIT_MARKER
ROX_ACPI_DEVICES=0
ROX_ACPI_FIRMWARE=no
```

The `ROX_ACPI_*` lines are written by the probe's init to `/dev/kmsg` (there is no console
device to print to): userspace does start, sees zero ACPI devices and no
`/sys/firmware/acpi`. There is no ACPI PCI root bridge, no ITS and no PL011, so "PCIe/MSI-X
via ACPI" cannot be asserted.

## Root cause

The failure is in Linux's arm64 ACPI architecture, not in the rox tables (every table was
parsed and checksum-verified, and the FADT's PSCI conduit and GTDT GSIVs were consumed):

* **RSDP discovery needs EFI.** `acpi_os_get_root_pointer()` (`drivers/acpi/osl.c`) looks
  at `efi.acpi20`/`efi.acpi` when `efi_enabled(EFI_CONFIG_TABLES)`; otherwise it calls
  `acpi_arch_get_root_pointer()` (a weak default returning 0 on arm64,
  `include/linux/acpi.h`) and, only when `CONFIG_ACPI_LEGACY_TABLES_LOOKUP` is enabled
  (x86 only), performs the EBDA/1 MiB scan. There is no non-EFI path on arm64, which is why
  the attempt has to use the `acpi_rsdp=`/kexec backdoor.
* **Table mapping needs an EFI memory map.** After `acpi_early_init()` sets
  `acpi_permanent_mmap`, every table access goes through `acpi_os_ioremap()`
  (`arch/arm64/kernel/acpi.c`), which starts with
  `WARN_ON_ONCE(!efi_enabled(EFI_MEMMAP)); return NULL;`. A direct `Image` boot has no EFI
  (`efi: UEFI not found.`), so `acpi_reallocate_root_table()` cannot map the tables, the
  namespace load fails with `AE_NO_ACPI_TABLES`, and ACPI device enumeration never
  happens — even though the early parsers already read the MADT, IORT and MCFG.
* **The remaining tables would not change this.** A DSDT describing the PL011, the PCIe
  root bridge and the ITS, an SPCR and a PPTT are all needed for a complete platform, but
  the namespace that would instantiate them cannot be loaded without EFI, so they cannot
  move the boot forward.

## What a real fix requires

An EFI firmware handoff: a UEFI system table with boot services, a memory map, an ACPI 2.0
configuration-table entry pointing at the RSDP, and entry into the kernel `Image`'s EFI stub
(which also needs a DSDT/SPCR/PPTT to describe the PL011 and the PCIe host bridge).
Alternatively, a kernel change that lets arm64 map ACPI tables without `EFI_MEMMAP`. Both
are outside this emulator's boot path and were explicitly out of scope; without one of them,
no amount of table writing can make Linux take the ACPI path on rox.

## Current state

* `crates/rox-system/src/acpi.rs` still generates the opt-in MADT/IORT/MCFG set
  (`ROX_ACPI=1`, `Machine::acpi_tables_with`/`acpi_tables_if_enabled`), including a
  QEMU differential fixture (`tests/system/acpi-qemu-diff.sh`).
* `Machine::boot_image` always uses the device tree and prints a one-time warning when
  `ROX_ACPI=1`.
* `crates/rox-system/src/acpi.rs::boot_probe` (test-only) builds the FADT/GTDT/DSDT and the
  six-entry XSDT/RSDP handoff used by the probe; the production boot path does not.
* The probe test asserts the transcript above. If a future change makes ACPI work, it fails
  on the "documented blocker changed" or "ACPI PCI Root Bridge" assertions rather than
  silently passing.

## Update (2026-12-02): ACPI boot through UEFI firmware works

The "real fix" above now exists: `rox system --bios QEMU_EFI.fd` boots EDK2 ArmVirtQemu from
CFI flash (`crates/rox-system/src/pflash.rs`), hands it the complete ACPI table set through
fw_cfg and QEMU's linker/loader script (`crates/rox-system/src/fw_cfg.rs`,
`crates/rox-system/src/acpi_fw.rs`: FADT/DSDT/MADT/GTDT/MCFG/SPCR/IORT/PPTT), and EDK2 boots the
kernel with an EFI memory map and an ACPI 2.0 configuration table. Linux then enumerates the
PL011 (SPCR + `ARMH0011`), the virtio-mmio slots (`LNRO0005`) and the PCIe root bridge
(`PNP0A08`) from the namespace. `crates/rox-cli/tests/system_uefi.rs` boots Alpine this way.
The direct-kernel path described above is unchanged and still uses the device tree.
