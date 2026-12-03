//! `rox system`: boot an arm64 Linux kernel on the full-system machine (crates/rox-system).
//!
//! The machine is QEMU's `virt` board: PL011 console, GICv3, arch timer, PSCI, virtio-mmio
//! block/net/9p/rng. This module is the qemu-system style front end: it turns the command line
//! into a [`Machine`], wires the PL011 to the terminal (raw mode on a tty, Ctrl-A x to quit),
//! runs the guest in short slices and maps the guest's end (poweroff, reboot, panic, a timeout)
//! to an exit status.
//!
//! Diagnostics: `--verbose` prints the configuration and the run's speed; with it,
//! `ROX_SYSTEM_STATS=1` dumps the system-JIT counters, and `ROX_SYSTEM_PROGRESS=1` prints the
//! retired-instruction and translation counters once a second while the guest runs.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use clap::{Args, ValueEnum};
use rox_system::kernel::{KernelImage, prepare_kernel};
use rox_system::{
    DEFAULT_IMAGE_CMDLINE, ExitReason, FirmwareConfig, MAX_VCPUS, Machine, MachineConfig,
    RunOutcome, SmpExecution,
};

use crate::{CliError, EXIT_ROX};

mod display;
pub(crate) mod fetch;
mod term;

/// The guest kernel panicked.
const EXIT_GUEST_PANIC: u8 = 1;
/// `--timeout` expired (as timeout(1)).
const EXIT_TIMEOUT: u8 = 124;

/// The kernel command line used without `--append`.
fn default_cmdline() -> String {
    // panic=-1: a panicking kernel resets at once, so rox can report it and exit.
    format!("{DEFAULT_IMAGE_CMDLINE} panic=-1")
}

/// System-mode execution engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum SystemEngine {
    /// System JIT: guest code translated to x86-64 (default)
    #[value(alias = "t1")]
    Jit,
    /// Reference interpreter: deterministic, about 6x slower
    #[value(alias = "t0", alias = "interpreter")]
    Interp,
}

/// How vCPUs map to host threads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum SystemThreads {
    /// All vCPUs on one host thread, round-robin (default)
    Coop,
    /// One host thread per vCPU (experimental)
    Parallel,
}

/// What drives the guest's architectural counter (`CNTVCT_EL0`, the generic timers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub(crate) enum SystemClock {
    /// The host wall clock, like qemu (default): guest timing measures real time
    Wall,
    /// Retired instructions at 62.5 MHz: deterministic, guest time measures guest work
    #[value(alias = "instructions", alias = "icount")]
    Virtual,
}

#[derive(Args, Debug)]
pub(crate) struct SystemCommand {
    /// Kernel: arm64 Image, Image.gz or EFI zboot vmlinuz
    #[arg(
        short = 'k',
        long,
        value_name = "FILE",
        required_unless_present_any = ["alpine", "bios"]
    )]
    kernel: Option<PathBuf>,
    /// UEFI firmware for flash bank 0 (e.g. EDK2 QEMU_EFI.fd); `--bios edk2` fetches a pinned
    /// build. The kernel/initrd/cmdline then go to the firmware through fw_cfg
    #[arg(long, value_name = "FILE")]
    bios: Option<String>,
    /// UEFI variable store for flash bank 1, updated in place [default: blank, not saved]
    #[arg(long, value_name = "FILE", requires = "bios")]
    vars: Option<PathBuf>,
    /// Read-only disk image (e.g. an installer ISO) for the firmware to boot from
    #[arg(long, value_name = "ISO", requires = "bios")]
    cdrom: Option<PathBuf>,
    /// Graphical console: `vnc` (127.0.0.1:5900) or `vnc=:N` (port 5900+N); ramfb framebuffer
    #[arg(long, value_name = "vnc[=:N]", requires = "bios")]
    display: Option<String>,
    /// With --bios: hand the OS the device tree instead of the ACPI tables
    #[arg(long, requires = "bios")]
    no_acpi: bool,
    /// Initramfs for the kernel (cpio, optionally compressed)
    #[arg(short = 'i', long, value_name = "FILE")]
    initrd: Option<PathBuf>,
    /// Raw disk image (e.g. ext4) as /dev/vda; FILE,ro attaches it read-only
    #[arg(short = 'd', long, value_name = "FILE[,ro]")]
    disk: Option<String>,
    /// Raw disk image as an NVMe namespace on PCIe (/dev/nvme0n1); FILE,ro is read-only
    #[arg(long, value_name = "FILE[,ro]")]
    nvme: Option<String>,
    /// xHCI USB controller with a HID keyboard and tablet; --usb=FILE[,ro] adds a USB disk
    #[arg(long, value_name = "FILE[,ro]", num_args = 0..=1, default_missing_value = "", require_equals = true)]
    usb: Option<String>,
    /// TPM 2.0 (TIS MMIO): built-in minimal TPM, or --tpm=SOCKET for a swtpm data socket
    #[arg(long, value_name = "SOCKET", num_args = 0..=1, default_missing_value = "", require_equals = true)]
    tpm: Option<String>,
    /// Kernel command line [default: console=ttyAMA0 earlycon panic=-1 ...]
    #[arg(short = 'a', long, value_name = "CMDLINE")]
    append: Option<String>,
    /// Number of vCPUs, 1 to 16
    #[arg(short = 's', long, value_name = "N", default_value_t = 1)]
    smp: u32,
    /// Guest RAM, e.g. 512M or 2G (a bare number is MiB)
    #[arg(short = 'm', long, value_name = "SIZE", default_value = "1G")]
    mem: String,
    /// User-mode network, see below (e.g. user,hostfwd=tcp::2222-:22)
    #[arg(long, value_name = "user[,hostfwd=..]")]
    net: Option<String>,
    /// Share a host directory over virtio-9p under TAG [default tag: rox]
    #[arg(long, value_name = "DIR[=TAG]")]
    share: Option<String>,
    /// Engine: jit (default) or interp
    #[arg(
        long,
        value_enum,
        value_name = "ENGINE",
        default_value = "jit",
        hide_default_value = true,
        hide_possible_values = true,
        ignore_case = true
    )]
    engine: SystemEngine,
    /// vCPU threads: parallel (default when --smp > 1 with wall clock) or coop
    #[arg(
        long,
        value_enum,
        value_name = "MODE",
        hide_possible_values = true,
        ignore_case = true
    )]
    threads: Option<SystemThreads>,
    /// Guest clock: wall (default) or virtual (one tick per retired instruction)
    #[arg(
        long,
        value_enum,
        value_name = "CLOCK",
        default_value = "wall",
        hide_default_value = true,
        hide_possible_values = true,
        ignore_case = true
    )]
    clock: SystemClock,
    /// Stop the guest after SECS seconds of wall time (exit status 124)
    #[arg(long, value_name = "SECS")]
    timeout: Option<f64>,
    /// Write the generated device tree blob to FILE
    #[arg(long, value_name = "FILE")]
    dtb_out: Option<PathBuf>,
    /// Boot Alpine Linux to a shell (downloaded once to ~/.cache/rox/system)
    #[arg(long)]
    alpine: bool,
    /// Print the machine configuration and timing to stderr
    #[arg(short = 'v', long)]
    verbose: bool,
}

pub(crate) const AFTER_HELP: &str = "\
Console:
  The guest's serial console (ttyAMA0) is this terminal. Ctrl-A x quits, Ctrl-A h shows
  help, Ctrl-A Ctrl-A sends Ctrl-A; Ctrl-C goes to the guest. Pipes work too: rox feeds stdin
  to the guest console and copies its output to stdout.

Devices:
  --disk      virtio-blk /dev/vda, e.g. -a 'console=ttyAMA0 root=/dev/vda rw'
  --nvme      NVMe controller on PCIe (/dev/nvme0n1; UEFI NvmExpressDxe and Windows stornvme)
  --usb       xHCI controller with USB HID keyboard + tablet (VNC input goes to them too);
              --usb=FILE adds a USB mass-storage disk (/dev/sda)
  --tpm       TPM 2.0 over TIS MMIO (device tree tcg,tpm-tis-mmio; ACPI TPM2 + MSFT0101):
              a built-in minimal TPM (probe, PCRs, RNG), or --tpm=SOCKET for swtpm's
              data socket (the full TPM Windows 11 needs)
  --net user  virtio-net with a user-mode NAT: the guest is 10.0.2.15/24 with gateway 10.0.2.2
              (configure it statically: no DHCP). Guest TCP/UDP to 10.0.2.2:PORT reaches the
              host's 127.0.0.1:PORT; hostfwd=tcp::HOSTPORT-:GUESTPORT forwards the other way
  --share     virtio-9p: mount -t 9p -o trans=virtio TAG /mnt
  Always:     PL011 console, PL031 RTC, virtio-rng, GICv3, PSCI (poweroff, reboot, SMP)

Exit status:
  0 when the guest powers off or reboots (or on Ctrl-A x), 1 if the guest kernel panics,
  124 on --timeout, 125 if rox fails (bad image, emulation error), 126/127 for unreadable or
  missing files.

Examples:
  rox system --alpine                       Alpine shell (downloads 18 MB the first time)
  rox system --alpine --smp 4 --mem 2G
  rox system -k Image -i initramfs.cpio.gz
  rox system -k Image -d rootfs.ext4 -a 'console=ttyAMA0 root=/dev/vda rw'
  rox system --alpine --net user,hostfwd=tcp::8080-:80 --share ./work=work
  printf 'uname -a\npoweroff -f\n' | rox system --alpine --timeout 300";

/// Parse a memory size: plain bytes or a K/M/G suffix (binary units, like qemu -m).
fn parse_size(text: &str) -> Result<u64, String> {
    let t = text.trim();
    let (digits, mult) = match t.char_indices().last() {
        Some((i, c)) if c.is_ascii_alphabetic() => {
            let mult = match c.to_ascii_uppercase() {
                'K' => 1u64 << 10,
                'M' => 1 << 20,
                'G' => 1 << 30,
                _ => return Err(format!("--mem {text}: unknown unit (use K, M or G)")),
            };
            (&t[..i], mult)
        }
        // qemu reads a bare number as MiB.
        _ => (t, 1 << 20),
    };
    let value: u64 = digits
        .parse()
        .map_err(|_| format!("--mem {text}: expected a size like 512M or 2G"))?;
    value
        .checked_mul(mult)
        .ok_or_else(|| format!("--mem {text}: too large"))
}

/// `--net user[,hostfwd=tcp::H-:G]...`: the host-to-guest forwards.
fn parse_net(text: &str) -> Result<Vec<(u16, u16)>, String> {
    let mut parts = text.split(',');
    match parts.next() {
        Some("user") => {}
        Some(other) => {
            return Err(format!(
                "--net {other}: only user-mode networking (`user`) is supported"
            ));
        }
        None => unreachable!(),
    }
    let mut forwards = Vec::new();
    for part in parts {
        let Some(spec) = part.strip_prefix("hostfwd=") else {
            return Err(format!(
                "--net: unknown option {part:?} (expected hostfwd=tcp::HOSTPORT-:GUESTPORT)"
            ));
        };
        let bad = || format!("--net hostfwd={spec}: expected tcp::HOSTPORT-:GUESTPORT");
        let rest = spec.strip_prefix("tcp:").ok_or_else(bad)?;
        let (host, guest) = rest.split_once('-').ok_or_else(bad)?;
        let host = host.rsplit(':').next().ok_or_else(bad)?;
        let guest = guest.rsplit(':').next().ok_or_else(bad)?;
        let host: u16 = host.parse().map_err(|_| bad())?;
        let guest: u16 = guest.parse().map_err(|_| bad())?;
        if guest == 0 {
            return Err(bad());
        }
        forwards.push((host, guest));
    }
    Ok(forwards)
}

/// Everything the run needs, validated.
struct Plan {
    kernel: Option<PathBuf>,
    bios: Option<PathBuf>,
    vars: Option<PathBuf>,
    cdrom: Option<PathBuf>,
    vnc_port: Option<u16>,
    acpi: bool,
    initrd: Option<PathBuf>,
    disk: Option<(PathBuf, bool)>,
    nvme: Option<(PathBuf, bool)>,
    usb: Option<Option<(PathBuf, bool)>>,
    tpm: Option<Option<PathBuf>>,
    cmdline: String,
    smp: u32,
    ram: u64,
    net: Option<Vec<(u16, u16)>>,
    share: Option<(PathBuf, String)>,
    engine: SystemEngine,
    threads: SystemThreads,
    clock: SystemClock,
    timeout: Option<Duration>,
    dtb_out: Option<PathBuf>,
    verbose: bool,
}

fn plan(cmd: SystemCommand) -> Result<Plan, CliError> {
    let mut kernel = cmd.kernel;
    let mut initrd = cmd.initrd;
    if cmd.alpine {
        let files = fetch::alpine().map_err(|e| {
            CliError::new(EXIT_ROX, format!("rox system --alpine: {e}"))
                .hint("check the network connection, or pass --kernel/--initrd yourself")
        })?;
        kernel.get_or_insert(files.kernel);
        initrd.get_or_insert(files.initrd);
    }
    let bios = match cmd.bios.as_deref() {
        Some("edk2") => Some(fetch::edk2().map_err(|e| {
            CliError::new(EXIT_ROX, format!("rox system --bios edk2: {e}"))
                .hint("check the network connection, or pass --bios /usr/share/qemu-efi-aarch64/QEMU_EFI.fd")
        })?),
        Some(path) => Some(PathBuf::from(path)),
        None => None,
    };
    let vnc_port = match cmd.display.as_deref() {
        None | Some("none") => None,
        Some("vnc") => Some(5900),
        Some(spec) => match spec
            .strip_prefix("vnc=:")
            .and_then(|n| n.parse::<u16>().ok())
        {
            Some(n) if n < 100 => Some(5900 + n),
            _ => {
                return Err(CliError::usage(format!(
                    "--display {spec}: expected vnc or vnc=:N (N below 100)"
                )));
            }
        },
    };
    if !(1..=MAX_VCPUS as u32).contains(&cmd.smp) {
        return Err(CliError::usage(format!(
            "--smp {}: rox supports 1 to {MAX_VCPUS} vCPUs",
            cmd.smp
        )));
    }
    let ram = parse_size(&cmd.mem)?;
    // RAM starts at 1 GiB and must stay below the 4 GiB boundary the DTB layout assumes.
    if !(16 << 20..=3 << 30).contains(&ram) || ram % 4096 != 0 {
        return Err(CliError::usage(format!(
            "--mem {}: choose between 16M and 3G",
            cmd.mem
        )));
    }
    let disk_spec = |spec: String| {
        let (path, ro) = match spec.strip_suffix(",ro") {
            Some(path) => (path.to_string(), true),
            None => (spec.strip_suffix(",rw").unwrap_or(&spec).to_string(), false),
        };
        (PathBuf::from(path), ro)
    };
    let disk = cmd.disk.map(disk_spec);
    let nvme = cmd.nvme.map(disk_spec);
    let usb = cmd
        .usb
        .map(|spec| (!spec.is_empty()).then(|| disk_spec(spec)));
    let net = cmd.net.as_deref().map(parse_net).transpose()?;
    let share = match cmd.share {
        Some(spec) => {
            let (dir, tag) = match spec.rsplit_once('=') {
                Some((dir, tag)) if !tag.is_empty() && !tag.contains('/') => {
                    (dir.to_string(), tag.to_string())
                }
                _ => (spec.clone(), "rox".to_string()),
            };
            if !Path::new(&dir).is_dir() {
                return Err(CliError::usage(format!("--share {dir}: not a directory")));
            }
            if tag.len() > 31 {
                return Err(CliError::usage(format!(
                    "--share tag {tag:?} is longer than 31 bytes"
                )));
            }
            Some((PathBuf::from(dir), tag))
        }
        None => None,
    };
    // Use one host thread per vCPU by default for multi-core wall-clock runs; keep
    // cooperative scheduling for single-vCPU runs (no extra thread overhead) and for
    // `--clock virtual` (deterministic round-robin execution).
    let threads = cmd.threads.unwrap_or(
        if cmd.smp > 1 && cmd.clock == SystemClock::Wall {
            SystemThreads::Parallel
        } else {
            SystemThreads::Coop
        },
    );
    let timeout = match cmd.timeout {
        Some(secs) if secs.is_finite() && secs > 0.0 => Some(Duration::from_secs_f64(secs)),
        Some(secs) => {
            return Err(CliError::usage(format!(
                "--timeout {secs}: expected a positive number of seconds"
            )));
        }
        None => None,
    };
    Ok(Plan {
        kernel,
        bios,
        vars: cmd.vars,
        cdrom: cmd.cdrom,
        vnc_port,
        acpi: !cmd.no_acpi,
        initrd,
        disk,
        nvme,
        usb,
        tpm: cmd.tpm.map(|s| (!s.is_empty()).then(|| PathBuf::from(s))),
        cmdline: cmd.append.unwrap_or_else(default_cmdline),
        smp: cmd.smp,
        ram,
        net,
        share,
        engine: cmd.engine,
        threads,
        clock: cmd.clock,
        timeout,
        dtb_out: cmd.dtb_out,
        verbose: cmd.verbose,
    })
}

fn read_file(what: &str, path: &Path) -> Result<Vec<u8>, CliError> {
    std::fs::read(path).map_err(|e| {
        let code = if e.kind() == std::io::ErrorKind::NotFound {
            crate::EXIT_NOT_FOUND
        } else {
            crate::EXIT_CANNOT_RUN
        };
        CliError::new(code, format!("{what} {}: {e}", path.display()))
    })
}

/// Build and boot the machine.
fn build(plan: &Plan) -> Result<Machine, CliError> {
    let initrd = plan
        .initrd
        .as_deref()
        .map(|path| read_file("initrd", path))
        .transpose()?;
    let config = MachineConfig {
        ram_size: plan.ram,
        cpu_id: 0,
        cpu_count: plan.smp,
        execution: match plan.threads {
            SystemThreads::Parallel => SmpExecution::HostThreads,
            SystemThreads::Coop => SmpExecution::Cooperative,
        },
    };
    let mut machine = Machine::new(config)
        .map_err(|e| CliError::usage(format!("cannot create the machine: {e}")))?;
    // An idle guest must not spin. While it boots (and for the whole of a scripted run) idle
    // time is skipped outright; once a person types on a terminal the guest clock follows the
    // wall clock, so `sleep 1` takes a second (see `run_loop`).
    machine.set_realtime_idle(true);
    machine.set_idle_warp(true);
    machine.set_wall_clock(plan.clock == SystemClock::Wall);
    if plan.engine == SystemEngine::Jit && !machine.enable_system_jit() {
        return Err(CliError::usage(
            "the system JIT could not be enabled (code cache allocation failed); try --engine interp",
        ));
    }
    if let Some((path, ro)) = &plan.disk {
        let attached = if *ro {
            machine.attach_block_file_read_only(path)
        } else {
            machine.attach_block_file(path)
        };
        attached.map_err(|e| {
            CliError::new(
                crate::EXIT_CANNOT_RUN,
                format!("--disk {}: {e}", path.display()),
            )
            .hint(if *ro {
                "check that the file exists and is readable"
            } else {
                "check that the file exists and is writable, or append ,ro"
            })
        })?;
    }
    if let Some((path, ro)) = &plan.nvme {
        machine.attach_nvme(path, *ro).map_err(|e| {
            CliError::new(
                crate::EXIT_CANNOT_RUN,
                format!("--nvme {}: {e}", path.display()),
            )
            .hint("check that the file exists and is writable, or append ,ro")
        })?;
    }
    if let Some(socket) = &plan.tpm {
        machine.attach_tpm(socket.as_deref()).map_err(|e| {
            let what = socket.as_ref().map_or(String::new(), |p| format!(" {}", p.display()));
            CliError::new(crate::EXIT_CANNOT_RUN, format!("--tpm{what}: {e}")).hint(
                "start swtpm first: swtpm socket --tpm2 --server type=unixio,path=SOCKET \\
                 --ctrl type=unixio,path=SOCKET.ctrl --flags not-need-init,startup-clear --tpmstate dir=DIR",
            )
        })?;
    }
    if let Some(disk) = &plan.usb {
        machine
            .attach_xhci(disk.as_ref().map(|(path, ro)| (path.as_path(), *ro)))
            .map_err(|e| {
                let what = disk.as_ref().map_or(String::new(), |(p, _)| format!(" {}", p.display()));
                CliError::new(crate::EXIT_CANNOT_RUN, format!("--usb{what}: {e}"))
            })?;
    }
    if let Some(forwards) = &plan.net {
        machine
            .attach_net()
            .map_err(|e| CliError::usage(format!("--net: {e}")))?;
        for &(host, guest) in forwards {
            let bound = machine.net_forward(host, guest).map_err(|e| {
                CliError::usage(format!(
                    "--net hostfwd: cannot listen on 127.0.0.1:{host}: {e}"
                ))
            })?;
            if plan.verbose || host == 0 {
                eprintln!("rox: forwarding 127.0.0.1:{bound} -> guest port {guest}");
            }
        }
    }
    if let Some((dir, tag)) = &plan.share {
        machine
            .attach_9p(dir, tag)
            .map_err(|e| CliError::usage(format!("--share {}: {e}", dir.display())))?;
    }
    // Entropy for the guest's CRNG: without it early userspace can stall on getrandom.
    machine.attach_rng();
    if let Some(bios) = &plan.bios {
        boot_firmware(&mut machine, plan, bios, initrd)?;
        return Ok(machine);
    }
    let kernel_path = plan.kernel.as_ref().expect("clap requires --kernel");
    let kernel_bytes = read_file("kernel", kernel_path)?;
    let kernel = prepare_kernel(kernel_bytes).map_err(|e| {
        CliError::new(
            crate::EXIT_CANNOT_RUN,
            format!("kernel {}: {e}", kernel_path.display()),
        )
    })?;
    match kernel {
        KernelImage::Image { bytes, source } => {
            if plan.verbose {
                eprintln!(
                    "rox: kernel {} ({source}, {} MiB)",
                    kernel_path.display(),
                    bytes.len() >> 20
                );
            }
            machine
                .boot_image_bytes(&bytes, initrd.as_deref(), &plan.cmdline)
                .map_err(|e| {
                    CliError::new(
                        crate::EXIT_CANNOT_RUN,
                        format!("cannot boot {}: {e}", kernel_path.display()),
                    )
                    .hint("try a larger --mem")
                })?;
        }
        KernelImage::Elf(bytes) => {
            if initrd.is_some() {
                return Err(CliError::usage(
                    "--initrd needs a Linux Image kernel, not a bare-metal ELF",
                ));
            }
            let entry = machine.load_elf(&bytes).map_err(|e| {
                CliError::new(
                    crate::EXIT_CANNOT_RUN,
                    format!("cannot load ELF {}: {e}", kernel_path.display()),
                )
            })?;
            machine
                .boot(entry)
                .map_err(|e| CliError::usage(format!("cannot boot the ELF: {e}")))?;
        }
    }
    if let Some(path) = &plan.dtb_out {
        let dtb = read_dtb(&machine)?;
        std::fs::write(path, dtb)
            .map_err(|e| CliError::usage(format!("--dtb-out {}: {e}", path.display())))?;
    }
    Ok(machine)
}

/// Boot UEFI firmware: flash, fw_cfg (kernel/initrd/cmdline, ACPI, ramfb) and the CD.
fn boot_firmware(
    machine: &mut Machine,
    plan: &Plan,
    bios: &Path,
    initrd: Option<Vec<u8>>,
) -> Result<(), CliError> {
    if let Some(iso) = &plan.cdrom {
        if plan.disk.is_some() {
            machine.attach_block_file_pci_read_only(iso)
        } else {
            machine.attach_block_file_read_only(iso)
        }
        .map_err(|e| {
            CliError::new(
                crate::EXIT_CANNOT_RUN,
                format!("--cdrom {}: {e}", iso.display()),
            )
        })?;
    }
    if plan.vnc_port.is_some() {
        machine.attach_keyboard();
        machine.attach_tablet();
    }
    let kernel = plan
        .kernel
        .as_ref()
        .map(|path| read_file("kernel", path))
        .transpose()?;
    let config = FirmwareConfig {
        code: bios.to_path_buf(),
        vars: plan.vars.clone(),
        cmdline: kernel.as_ref().map(|_| plan.cmdline.clone()),
        kernel,
        initrd,
        ramfb: plan.vnc_port.is_some(),
        acpi: plan.acpi,
    };
    machine.boot_firmware(&config).map_err(|e| {
        CliError::new(
            crate::EXIT_CANNOT_RUN,
            format!("cannot boot firmware {}: {e}", bios.display()),
        )
    })?;
    if plan.verbose {
        eprintln!(
            "rox: firmware {} (vars {}), ACPI {}",
            bios.display(),
            plan.vars
                .as_ref()
                .map_or("blank".to_string(), |p| p.display().to_string()),
            if plan.acpi { "on" } else { "off" }
        );
    }
    Ok(())
}

/// The flattened device tree the machine placed in guest RAM.
fn read_dtb(machine: &Machine) -> Result<Vec<u8>, CliError> {
    let ram = machine.memory().ram();
    let addr = machine.dtb_addr();
    let mut header = [0u8; 8];
    ram.read(addr, &mut header)
        .map_err(|e| CliError::usage(format!("cannot read the device tree: {e:?}")))?;
    let size = u32::from_be_bytes(header[4..8].try_into().unwrap()) as usize;
    let mut blob = vec![0u8; size];
    ram.read(addr, &mut blob)
        .map_err(|e| CliError::usage(format!("cannot read the device tree: {e:?}")))?;
    Ok(blob)
}

/// Ctrl-A escape handling for console input (qemu's `-nographic` convention).
#[derive(Default)]
struct Escape {
    pending: bool,
}

enum Input {
    Bytes(Vec<u8>),
    Quit,
}

impl Escape {
    fn feed(&mut self, data: &[u8], out: &mut Vec<u8>) -> bool {
        for &byte in data {
            if self.pending {
                self.pending = false;
                match byte {
                    b'x' | b'X' => return true,
                    b'h' | b'H' | b'?' => {
                        term::eprint_raw(
                            "\nC-a h    print this help\nC-a x    exit rox\nC-a C-a  send C-a\n",
                        );
                    }
                    0x01 => out.push(0x01),
                    _ => {}
                }
            } else if byte == 0x01 {
                self.pending = true;
            } else {
                out.push(byte);
            }
        }
        false
    }
}

/// Read stdin on its own thread so the run loop never blocks on it.
fn spawn_stdin() -> mpsc::Receiver<Input> {
    let (tx, rx) = mpsc::channel();
    std::thread::Builder::new()
        .name("rox-console-in".into())
        .spawn(move || {
            let mut stdin = std::io::stdin().lock();
            let mut escape = Escape::default();
            let mut buf = [0u8; 4096];
            loop {
                let n = match stdin.read(&mut buf) {
                    Ok(0) | Err(_) => return,
                    Ok(n) => n,
                };
                let mut bytes = Vec::with_capacity(n);
                let quit = escape.feed(&buf[..n], &mut bytes);
                if !bytes.is_empty() && tx.send(Input::Bytes(bytes)).is_err() {
                    return;
                }
                if quit {
                    let _ = tx.send(Input::Quit);
                    return;
                }
            }
        })
        .expect("spawn console input thread");
    rx
}

/// Finds `Kernel panic - not syncing` across slice boundaries.
struct PanicWatch {
    tail: Vec<u8>,
    seen: Option<Instant>,
}

const PANIC_MARK: &[u8] = b"Kernel panic - not syncing";

impl PanicWatch {
    fn feed(&mut self, data: &[u8]) {
        if self.seen.is_some() || data.is_empty() {
            return;
        }
        self.tail.extend_from_slice(data);
        if self.tail.windows(PANIC_MARK.len()).any(|w| w == PANIC_MARK) {
            self.seen = Some(Instant::now());
        }
        let keep = PANIC_MARK.len();
        if self.tail.len() > keep {
            self.tail.drain(..self.tail.len() - keep);
        }
    }
}

/// `rox system`.
pub(crate) fn run(cmd: SystemCommand) -> Result<u8, CliError> {
    let plan = plan(cmd)?;
    let started = Instant::now();
    let mut machine = build(&plan)?;
    if plan.verbose {
        eprintln!(
            "rox: {} vCPU{}, {} MiB RAM, engine {:?}, threads {:?}, clock {:?}, cmdline {:?} (setup {:.2}s)",
            plan.smp,
            if plan.smp == 1 { "" } else { "s" },
            plan.ram >> 20,
            plan.engine,
            plan.threads,
            plan.clock,
            plan.cmdline,
            started.elapsed().as_secs_f64()
        );
    }
    let raw = term::RawGuard::enter();
    let input = spawn_stdin();
    let run_start = Instant::now();
    let code = run_loop(&mut machine, &plan, &input, started);
    drop(raw);
    if plan.verbose {
        report_stats(&machine, run_start.elapsed());
    }
    code
}

/// `--verbose`: how fast the guest ran and how much of it the JIT executed.
fn report_stats(machine: &Machine, wall: Duration) {
    let executed = machine.executed();
    let secs = wall.as_secs_f64().max(1e-9);
    let idle = IDLE_NANOS.load(Ordering::Relaxed) as f64 / 1e9;
    eprintln!(
        "rox: {executed} guest instructions in {secs:.2}s ({:.0} MIPS while running), \
         {idle:.2}s idle",
        executed as f64 / (secs - idle).max(1e-9) / 1e6
    );
    if let Some(stats) = machine.system_jit_stats() {
        let share = stats.guest_insns as f64 * 100.0 / (executed.max(1) as f64);
        eprintln!(
            "rox: jit: {:.1}% of instructions translated, {} blocks translated, {} runs, \
             {} interpreter fallbacks, {} code-cache flushes",
            share,
            stats.blocks_translated,
            stats.blocks_run,
            stats.interpreter_fallbacks,
            stats.cache_recycles
        );
        if let Some(mut reasons) = machine.system_jit_fallback_reasons()
            && !reasons.is_empty()
        {
            reasons.sort_by(|a, b| b.1.cmp(&a.1));
            let list: Vec<String> = reasons
                .iter()
                .map(|(what, count)| format!("{what} {count}"))
                .collect();
            eprintln!("rox: jit: interpreter fallbacks by reason: {}", list.join(", "));
        }
        if std::env::var_os("ROX_SYSTEM_STATS").is_some() {
            eprintln!("rox: {stats:#?}");
            if let Some(per_cpu) = machine.system_jit_per_cpu_stats() {
                for (index, cpu) in per_cpu.iter().enumerate() {
                    eprintln!(
                        "rox: jit cpu{index}: {} instructions, {} blocks translated, {} runs",
                        cpu.guest_insns, cpu.blocks_translated, cpu.blocks_run
                    );
                }
            }
        }
    }
}

static STDOUT_BROKEN: AtomicBool = AtomicBool::new(false);
/// Wall time the run loop slept because the guest was idle (for `--verbose`).
static IDLE_NANOS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn emit(out: &mut std::io::StdoutLock<'_>, data: &[u8]) {
    if data.is_empty() || STDOUT_BROKEN.load(Ordering::Relaxed) {
        return;
    }
    if out.write_all(data).and_then(|()| out.flush()).is_err() {
        STDOUT_BROKEN.store(true, Ordering::Relaxed);
    }
}

fn run_loop(
    machine: &mut Machine,
    plan: &Plan,
    input: &mpsc::Receiver<Input>,
    started: Instant,
) -> Result<u8, CliError> {
    /// Wall time one slice should take: short enough for interactive echo, longer in
    /// host-thread mode so the worker threads are not torn down and respawned 100 times/s.
    const MIN_CHUNK: u64 = 50_000;
    const MAX_CHUNK: u64 = 2_000_000_000;
    let interactive = term::stdin_is_tty();
    let slice = match (plan.threads, interactive || plan.vnc_port.is_some()) {
        (SystemThreads::Parallel, false) => Duration::from_millis(50),
        (SystemThreads::Parallel, true) => Duration::from_millis(20),
        (SystemThreads::Coop, _) => Duration::from_millis(10),
    };
    let deadline = plan.timeout.map(|t| started + t);
    let mut chunk: u64 = 1_000_000;
    let mut stdout = std::io::stdout().lock();
    let mut panic = PanicWatch {
        tail: Vec::new(),
        seen: None,
    };
    let mut input_open = true;
    let progress = std::env::var_os("ROX_SYSTEM_PROGRESS").is_some();
    let mut last_progress = Instant::now();
    let mut display = match plan.vnc_port {
        Some(port) => Some(display::Display::start(port).map_err(|e| {
            CliError::usage(format!(
                "--display vnc: cannot listen on 127.0.0.1:{port}: {e}"
            ))
        })?),
        None => None,
    };
    loop {
        // An idle guest (see Machine::set_realtime_idle) may sleep until its next timer
        // deadline; console input wakes it at once.
        let idle = machine
            .idle_until()
            .map(|until| until.saturating_duration_since(Instant::now()))
            .filter(|wait| !wait.is_zero());
        let idle_start = Instant::now();
        let mut first = match (idle, input_open) {
            (Some(wait), true) => match input.recv_timeout(wait) {
                Ok(message) => Some(message),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    input_open = false;
                    None
                }
            },
            (Some(wait), false) => {
                std::thread::sleep(wait);
                None
            }
            (None, _) => None,
        };
        if idle.is_some() {
            IDLE_NANOS.fetch_add(idle_start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        while input_open {
            let message = match first.take() {
                Some(message) => message,
                None => match input.try_recv() {
                    Ok(message) => message,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        input_open = false;
                        break;
                    }
                },
            };
            match message {
                Input::Bytes(bytes) => {
                    if interactive {
                        machine.set_idle_warp(false);
                    }
                    machine.push_console_input(&bytes);
                }
                Input::Quit => {
                    flush_console(machine, &mut stdout, &mut panic);
                    term::eprint_raw("\nrox: terminated (Ctrl-A x)\n");
                    return Ok(0);
                }
            }
        }
        if progress && last_progress.elapsed() >= Duration::from_secs(1) {
            last_progress = Instant::now();
            if let Some(st) = machine.system_jit_stats() {
                eprintln!(
                    "\r\n[rox progress] exec={} pc={:x?} translated={} lowreval={} tlbi={} smc={} maint={} recycles={} fallbacks={}\r",
                    machine.executed(),
                    machine
                        .cpus()
                        .iter()
                        .map(|vcpu| vcpu.cpu().state().pc)
                        .collect::<Vec<_>>(),
                    st.blocks_translated,
                    st.low_half_revalidations,
                    st.tlbi_invalidations,
                    st.smc_invalidations,
                    st.maintenance_invalidations,
                    st.cache_recycles,
                    st.interpreter_fallbacks
                );
            }
        }
        let slice_start = Instant::now();
        if let Some(display) = display.as_mut() {
            display.pump(machine);
        }
        let outcome = machine.run(chunk);
        let elapsed = slice_start.elapsed();
        flush_console(machine, &mut stdout, &mut panic);
        // Keep each slice near `slice` of wall time.
        let nanos = elapsed.as_nanos().max(1) as u64;
        let ideal = (chunk as u128 * slice.as_nanos() / u128::from(nanos)) as u64;
        chunk = ideal
            .clamp(chunk / 2, chunk.saturating_mul(2))
            .clamp(MIN_CHUNK, MAX_CHUNK);
        match outcome {
            RunOutcome::Exit { reason, .. } => {
                if plan.verbose {
                    eprintln!(
                        "rox: guest stopped ({reason:?}) after {:.2}s",
                        started.elapsed().as_secs_f64()
                    );
                }
                if panic.seen.is_some() {
                    term::eprint_raw("\nrox: the guest kernel panicked\n");
                    return Ok(EXIT_GUEST_PANIC);
                }
                if reason == ExitReason::PsciSystemReset {
                    term::eprint_raw("rox: guest requested a reboot; exiting\n");
                }
                return Ok(0);
            }
            RunOutcome::Trap { trap, executed } => {
                term::eprint_raw("\n");
                return Err(CliError::new(
                    EXIT_ROX,
                    format!("system emulation stopped after {executed} instructions: {trap:?}"),
                )
                .hint("retry with --engine interp; if it persists, please report it"));
            }
            RunOutcome::BudgetExhausted { .. } => {}
        }
        if let Some(when) = panic.seen
            && when.elapsed() > Duration::from_secs(2)
        {
            term::eprint_raw("\nrox: the guest kernel panicked\n");
            return Ok(EXIT_GUEST_PANIC);
        }
        if let Some(deadline) = deadline
            && Instant::now() >= deadline
        {
            term::eprint_raw(&format!(
                "\nrox: --timeout: stopped the guest after {:.1}s\n",
                started.elapsed().as_secs_f64()
            ));
            return Ok(EXIT_TIMEOUT);
        }
    }
}

fn flush_console(
    machine: &mut Machine,
    stdout: &mut std::io::StdoutLock<'_>,
    panic: &mut PanicWatch,
) {
    if let Some(uart) = machine.uart() {
        let out = uart.take_output();
        panic.feed(&out);
        emit(stdout, &out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        assert_eq!(parse_size("1G").unwrap(), 1 << 30);
        assert_eq!(parse_size("512m").unwrap(), 512 << 20);
        assert_eq!(parse_size("256").unwrap(), 256 << 20);
        assert_eq!(parse_size("64K").unwrap(), 64 << 10);
        assert!(parse_size("1T").is_err());
        assert!(parse_size("abc").is_err());
    }

    #[test]
    fn net_specs() {
        assert_eq!(parse_net("user").unwrap(), vec![]);
        assert_eq!(
            parse_net("user,hostfwd=tcp::2222-:22,hostfwd=tcp:127.0.0.1:8080-10.0.2.15:80")
                .unwrap(),
            vec![(2222, 22), (8080, 80)]
        );
        assert!(parse_net("tap").is_err());
        assert!(parse_net("user,hostfwd=udp::1-:2").is_err());
        assert!(parse_net("user,foo=bar").is_err());
    }

    #[test]
    fn escape_sequences() {
        let mut e = Escape::default();
        let mut out = Vec::new();
        assert!(!e.feed(b"ab\x01\x01c", &mut out));
        assert_eq!(out, b"ab\x01c");
        out.clear();
        assert!(!e.feed(b"z\x01", &mut out));
        assert!(e.feed(b"x", &mut out));
        assert_eq!(out, b"z");
    }

    #[test]
    fn panic_watch_spans_chunks() {
        let mut w = PanicWatch {
            tail: Vec::new(),
            seen: None,
        };
        w.feed(b"[ 1.0] Kernel pan");
        assert!(w.seen.is_none());
        w.feed(b"ic - not syncing: VFS");
        assert!(w.seen.is_some());
    }
}
