# Booting Windows 11 on Arm in `rox system`: device status and checklist

No Windows image was used. Each device below was checked with stock Linux drivers and
EDK2 drivers instead.

## Devices (2026-12-03)

| Need | rox device | CLI | Verified with |
|---|---|---|---|
| Boot disk (stornvme) | NVMe 1.4 on PCIe (class 01/08/02, 1b36:0010) | `--nvme FILE[,ro]` | Linux nvme: squashfs mount, 1 MiB write read back, MSI-X via ITS, 1 and 4 vCPUs. EDK2 NvmExpressDxe: FS0 on `NVMe(0x1,..)`, Boot#### entry created |
| Keyboard/mouse (no virtio-input driver in Windows) | xHCI 1.0 (0c/03/30, 1b36:000d): HID boot keyboard, HID absolute tablet | `--usb` | Linux xhci_hcd + usbhid: "rox USB Keyboard"/"rox USB Tablet" input devices. EDK2 XhciDxe + UsbKbDxe: text typed in a VNC viewer reaches the UEFI shell. Unit test: interrupt-IN report delivery |
| Installer/USB stick | USB mass storage (BOT, SCSI) on the same xHCI | `--usb=FILE[,ro]` | Linux usb-storage: /dev/sda squashfs mount. EDK2 UsbMassStorageDxe: FS0 on `USB(0x2,0x0)` |
| TPM 2.0 | TIS/FIFO MMIO at 0x0c100000 (DT `tcg,tpm-tis-mmio`, ACPI TPM2 start method 6 + `MSFT0101`) | `--tpm` (built-in minimal TPM) or `--tpm=SOCKET` (swtpm) | Linux tpm_tis (Ubuntu 6.8 kernel): TPM 2.0, /dev/tpm0, PCR read, tpm-rng. EDK2 Tcg2 probes it (`Tpm2GetCapabilityPcrs`) |
| Display (GOP -> BasicDisplay) | ramfb through EDK2 QemuRamfbDxe | `--display vnc` | EDK2 GOP draws to VNC (existing). Windows uses the GOP framebuffer, so no bochs-display is needed yet |

Run the Linux gate with `tests/system/windev-guest.sh [nvme|xhci|all]`. It exits 2 (skip)
when the Alpine images are missing.

## Still needed for a Windows 11 ARM64 boot

1. **Full TPM 2.0.** The built-in MiniTpm only handles Startup, SelfTest, GetCapability,
   GetRandom, PCR_Read/Extend and the hierarchy controls. Windows needs keys, NV indices and
   sessions, so use `--tpm=SOCKET` with swtpm, which is not installed on this host:
   `swtpm socket --tpm2 --server type=unixio,path=S --ctrl type=unixio,path=S.ctrl --flags not-need-init,startup-clear --tpmstate dir=D`.
   The swtpm path has not been tested.
2. **Secure Boot.** Use an EDK2 build with `SECURE_BOOT_ENABLE` (the cached
   edk2-aarch64-code.fd is not checked). Enroll the PK/KEK/db/dbx variables with the
   Microsoft UEFI CA 2011 and Windows Production PCA 2011 certificates, either through a
   pre-enrolled `--vars` store (e.g. a vars template from a distro's `ovmf`/`qemu-efi`
   secboot package) or EnrollDefaultKeys.efi. Windows Setup also checks for TPM + Secure
   Boot unless the LabConfig bypass registry keys are set.
3. **SMBIOS.** No SMBIOS tables are provided (no `etc/smbios/smbios-tables` fw_cfg file).
   Windows wants type 0/1/3/4/17/19 entries; EDK2 SmbiosDxe can publish them from fw_cfg.
4. **ACPI power button / shutdown.** There is no GED (`ACPI0013`) or power-button device.
   The guest can power off through PSCI SYSTEM_OFF, but the host cannot request an orderly
   shutdown.
5. **RTC.** The PL031 is in the DT, but the firmware DSDT has no `ACPI000E`/RTC device.
   Windows keeps time through UEFI GetTime (EDK2 PL031 driver), which should work.
   Unverified.
6. **PSCI / SMCCC.** PSCI 1.1 VERSION is answered. Unknown SMCCC calls (TRNG, SOC_ID)
   return NOT_SUPPORTED in firmware boots, which Windows tolerates on QEMU. Not tested
   with Windows.
7. **PCIe.** There is one bus and 8 device slots, and the 16 MiB 32-bit BAR window holds
   no 64-bit or prefetchable window. A future bochs/VGA display BAR needs a larger window.
   Each INTx line is shared by slots `i` and `i+4`. Windows uses MSI-X for NVMe and xHCI.
8. **USB.** There are no isochronous transfers or streams. A short packet in the middle
   of a chained TD completes the TD with one event; Windows' usbxhci might also expect the
   final IOC event. Unverified.
9. **Memory.** Windows needs at least 4 GB of RAM for setup (`-m 4G`), and RAM above 4 GiB
   is not tested. 64 KiB pages are not needed (Windows uses 4 KiB).
10. **Parallel vCPUs.** `--threads parallel` misses timer wakeups when every vCPU idles in
   WFI: `sleep 3` never returns, on main too. xHCI enumeration therefore stalls there, while
   NVMe works. This is a pre-existing problem in the parallel backend's lane.
