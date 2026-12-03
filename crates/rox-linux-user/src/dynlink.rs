//! Dynamic linking: guest sysroot discovery, shared-object mapping, ELF symbol lookup,
//! relocation processing and static TLS setup for the initial thread.
//!
//! Two modes are supported and they are deliberately separate:
//!
//! * [`LoadMode::Interpreter`] is the glibc path. When the main image has `PT_INTERP` the
//!   interpreter (usually `ld-linux-aarch64.so.1`) is mapped from the guest sysroot, `AT_BASE`,
//!   `AT_PHDR` and `AT_ENTRY` are set to the values a Linux kernel would produce, and execution
//!   starts at the interpreter. The interpreter performs library loading, symbol resolution,
//!   `DT_RELA` processing and TLS setup itself, exactly as it would under a kernel or qemu-user.
//! * [`LoadMode::Eager`] is the built-in loader: `DT_NEEDED` libraries are mapped here, a
//!   breadth-first global symbol scope is built, `DT_RELA` (and `DT_RELR`) relocations are
//!   applied, the static TLS block is allocated and `TPIDR_EL0` is set. A hand-built dynamic
//!   image without an interpreter uses this path, as does a static-PIE image that needs its
//!   `R_AARCH64_RELATIVE` and TLS relocations applied.
//!
//! Only `DT_RELA` is emitted for AArch64. `R_AARCH64_IRELATIVE` (IFUNC) cannot be applied by a
//! loader that is not allowed to call guest code. A single-object static PIE carrying IFUNC
//! relocations therefore still gets its `RELATIVE`/TLS relocations applied here, but `IRELATIVE`
//! and `RELR` (whose addend is the value already stored at the target) are left to the image,
//! which is exactly what glibc's `_dl_relocate_static_pie` expects; its `PT_GNU_RELRO` range is
//! also left writable until that startup code protects it. Eager multi-object mode rejects
//! `IRELATIVE` with a clear error.
//!
//! Scope limits, on purpose: no symbol versioning, no `DT_REL`, no lazy binding (every
//! `JUMP_SLOT` is resolved eagerly), one thread, and no `DT_INIT`/`DT_INIT_ARRAY` execution.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use rox_mem::{
    AddressSpace, GUEST_MAX, GUEST_MIN, GuestAddr, MemErrorKind, PAGE_SIZE, Perms, VmaKind,
    align_up, page_base,
};

use crate::UserError;
use crate::elf::{
    DF_1_NOW, DF_BIND_NOW, DT_BIND_NOW, DT_FLAGS, DT_FLAGS_1, DT_GNU_HASH, DT_HASH, DT_JMPREL,
    DT_NEEDED, DT_NULL, DT_PLTREL, DT_PLTRELSZ, DT_RELA, DT_RELACOUNT, DT_RELAENT, DT_RELASZ,
    DT_RELR, DT_RELRSZ, DT_RPATH, DT_RUNPATH, DT_SONAME, DT_STRSZ, DT_STRTAB, DT_SYMENT, DT_SYMTAB,
    DynEntry, ELF_MAGIC, ET_DYN, ET_EXEC, ElfFile, PF_R, PF_W, PF_X, PT_DYNAMIC, PT_LOAD,
    ProgramHeader, R_AARCH64_ABS32, R_AARCH64_ABS64, R_AARCH64_GLOB_DAT, R_AARCH64_IRELATIVE,
    R_AARCH64_JUMP_SLOT, R_AARCH64_NONE, R_AARCH64_RELATIVE, R_AARCH64_TLS_DTPMOD32,
    R_AARCH64_TLS_DTPMOD64, R_AARCH64_TLS_DTPREL32, R_AARCH64_TLS_DTPREL64, R_AARCH64_TLS_TPREL32,
    R_AARCH64_TLS_TPREL64, RELA_ENT_SIZE, SHN_ABS, SHN_UNDEF, STB_LOCAL, STT_TLS, SYM_ENT_SIZE,
    dyn_value,
};

/// Number of bytes of thread control block that precede the first static TLS block.
///
/// AArch64 uses TLS variant I: `TPIDR_EL0` points at the TCB, and the static TLS blocks follow
/// it. glibc's `TLS_TCB_SIZE` is 16: `[TP+0]` is the DTV pointer and `[TP+8]` is unused here.
/// The first module's TLS block therefore starts at `TP + 16`, which is what the static linker
/// assumes when it folds `R_AARCH64_TLS_TPREL` relocations into local-exec code.
pub const TCB_SIZE: u64 = 16;
/// Preferred load address for the program interpreter.
pub const INTERP_BASE: GuestAddr = 0x1000_0000;
/// Preferred load address for the first eagerly loaded shared library.
pub const LIBRARY_BASE: GuestAddr = 0x2000_0000;
/// Upper bound on dynamically loaded objects, so a cyclic `DT_NEEDED` graph cannot run away.
const MAX_LIBRARIES: usize = 64;
/// Upper bound on a dynamic symbol index, for malformed hash tables.
const MAX_SYMBOLS: u64 = 1 << 20;
/// Longest dynamic string accepted (symbol, soname, rpath component).
const MAX_STRING: usize = 4096;

/// How a dynamic image is turned into a running process.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum LoadMode {
    /// Honour `PT_INTERP`: map the interpreter and jump to it (glibc).
    #[default]
    Interpreter,
    /// Ignore `PT_INTERP`, map `DT_NEEDED` libraries and relocate everything here.
    Eager,
}

/// Sysroots tried, in order, when none is configured: the Debian/Ubuntu cross root and the
/// qemu-user conventions (`/usr/gnemul/qemu-aarch64`, `/etc/qemu-binfmt/aarch64`).
pub const DEFAULT_SYSROOTS: [&str; 3] = [
    "/usr/aarch64-linux-gnu",
    "/usr/gnemul/qemu-aarch64",
    "/etc/qemu-binfmt/aarch64",
];

/// Standard AArch64 dynamic loaders whose presence at `/` identifies an AArch64 rootfs
/// (e.g. inside a Docker container or chroot).
const AARCH64_ROOT_LOADERS: [&str; 3] = [
    "lib/ld-linux-aarch64.so.1",
    "lib/ld-musl-aarch64.so.1",
    "usr/lib/ld-linux-aarch64.so.1",
];

fn has_aarch64_loader(root: &Path) -> bool {
    AARCH64_ROOT_LOADERS
        .iter()
        .any(|rel| root.join(rel).is_file())
}

/// A guest sysroot: the directory tree that supplies the interpreter and shared libraries.
///
/// The default is `/usr/aarch64-linux-gnu`, which is the Debian/Ubuntu cross sysroot. A full
/// arm64 rootfs works as well. The `ROX_SYSROOT` environment variable overrides the default, and
/// `--sysroot` on a CLI would be threaded through [`LoadConfig`](crate::loader::LoadConfig).
#[derive(Clone, Debug)]
pub struct Sysroot {
    root: PathBuf,
    extra: Vec<PathBuf>,
}

impl Sysroot {
    /// Create a sysroot rooted at `root`.
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Sysroot {
            root: root.into(),
            extra: Vec::new(),
        }
    }

    /// Locate a sysroot: explicit path, then `ROX_SYSROOT`, then the first of
    /// [`DEFAULT_SYSROOTS`] that exists, then `/` when the root filesystem itself carries an
    /// AArch64 dynamic loader (e.g. inside an AArch64 container or chroot).
    ///
    /// Returns `None` when no candidate directory exists.
    pub fn discover(explicit: Option<&Path>) -> Option<Sysroot> {
        if let Some(path) = explicit {
            return Some(Sysroot::new(path));
        }
        if let Some(value) = std::env::var_os("ROX_SYSROOT") {
            let path = PathBuf::from(value);
            if path.is_dir() {
                return Some(Sysroot::new(path));
            }
        }
        // The Debian/Ubuntu cross sysroot, then the places qemu-user's -L conventionally uses.
        if let Some(path) = DEFAULT_SYSROOTS
            .iter()
            .map(Path::new)
            .find(|path| path.is_dir())
        {
            return Some(Sysroot::new(path));
        }
        // Inside an AArch64 container or chroot, `/` itself is the guest rootfs.
        if has_aarch64_loader(Path::new("/")) {
            return Some(Sysroot::new("/"));
        }
        None
    }

    /// Root directory of the sysroot.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Add one directory to the library search path (before the sysroot defaults).
    pub fn add_search_dir(&mut self, dir: impl Into<PathBuf>) {
        self.extra.push(dir.into());
    }

    /// Library search directories, in order.
    pub fn search_dirs(&self) -> Vec<PathBuf> {
        let mut dirs = self.extra.clone();
        for relative in [
            "lib/aarch64-linux-gnu",
            "lib",
            "usr/lib/aarch64-linux-gnu",
            "usr/lib",
            "lib64",
            "usr/local/lib",
        ] {
            dirs.push(self.root.join(relative));
        }
        dirs
    }

    /// Resolve an absolute interpreter path from `PT_INTERP` against the sysroot.
    pub fn resolve_interp(&self, interp: &[u8]) -> Option<PathBuf> {
        let text = String::from_utf8_lossy(interp);
        let relative = text.trim_start_matches('/');
        let direct = self.root.join(relative);
        if direct.is_file() {
            return Some(direct);
        }
        let name = relative.rsplit('/').next().unwrap_or(relative);
        for dir in self.search_dirs() {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }

    /// Resolve a `DT_NEEDED` name (a SONAME or a relative/absolute path) to a file.
    ///
    /// `runpath` entries from the requesting object are searched first, then the standard
    /// sysroot directories.
    pub fn resolve_library(
        &self,
        name: &str,
        runpath: &[String],
        origin: Option<&Path>,
    ) -> Option<PathBuf> {
        if name.contains('/') {
            let relative = name.trim_start_matches('/');
            let direct = self.root.join(relative);
            if direct.is_file() {
                return Some(direct);
            }
        }
        let mut candidates: Vec<PathBuf> = Vec::new();
        for entry in runpath {
            if entry.contains("$ORIGIN") || entry.contains("$LIB") {
                let mut expanded = entry.to_string();
                if let Some(origin) = origin {
                    expanded = expanded.replace("$ORIGIN", &origin.to_string_lossy());
                }
                expanded = expanded.replace("$LIB", "lib");
                candidates.push(PathBuf::from(expanded));
            } else {
                candidates.push(self.root.join(entry.trim_start_matches('/')));
            }
        }
        candidates.extend(self.search_dirs());
        for dir in candidates {
            let candidate = if name.contains('/') {
                dir.join(name.trim_start_matches('/'))
            } else {
                dir.join(name)
            };
            if candidate.is_file() {
                return Some(candidate);
            }
        }
        None
    }
}

/// The `PT_TLS` description of one loaded object.
#[derive(Clone, Copy, Debug)]
pub struct TlsSegment {
    /// Virtual address of the initialization image, relative to the load bias.
    pub vaddr: u64,
    /// Bytes of initialization data copied into every thread.
    pub filesz: u64,
    /// Total per-thread block size (initialization data plus `.tbss`).
    pub memsz: u64,
    /// Required alignment of the block.
    pub align: u64,
}

/// One ELF64 symbol table entry, as read from guest memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Symbol {
    /// Offset of the name in the dynamic string table.
    pub name: u32,
    /// `st_info`: binding in the high nibble, type in the low nibble.
    pub info: u8,
    /// `st_other`: visibility in the low two bits.
    pub other: u8,
    /// Section index, or [`SHN_UNDEF`] for an undefined symbol.
    pub shndx: u16,
    /// Symbol value: a virtual address, or an offset inside the TLS block for `STT_TLS`.
    pub value: u64,
    /// Symbol size.
    pub size: u64,
}

impl Symbol {
    /// Binding (`STB_*`).
    pub fn bind(&self) -> u8 {
        self.info >> 4
    }

    /// Type (`STT_*`).
    pub fn kind(&self) -> u8 {
        self.info & 0xf
    }

    /// Whether the symbol is defined in the object that contains it.
    pub fn is_defined(&self) -> bool {
        self.shndx != SHN_UNDEF
    }
}

/// Dynamic-section data of one mapped object, with every address made absolute.
#[derive(Clone, Debug, Default)]
pub struct Dynamic {
    /// Address of the symbol table.
    pub symtab: GuestAddr,
    /// Address of the string table.
    pub strtab: GuestAddr,
    /// Size of the string table.
    pub strsz: u64,
    /// Size of one symbol entry.
    pub syment: u64,
    /// Address of the GNU hash table, if present.
    pub gnu_hash: GuestAddr,
    /// Address of the SysV hash table, if present.
    pub hash: GuestAddr,
    /// Address of `DT_RELA`.
    pub rela: GuestAddr,
    /// Size of the `DT_RELA` table.
    pub relasz: u64,
    /// Stride between `DT_RELA` entries.
    pub relaent: u64,
    /// Address of `DT_JMPREL` (`.rela.plt`).
    pub jmprel: GuestAddr,
    /// Size of `.rela.plt`.
    pub pltrelsz: u64,
    /// Address of `DT_RELR` (packed relative relocations), if any.
    pub relr: GuestAddr,
    /// Size of the `DT_RELR` table.
    pub relrsz: u64,
    /// Number of leading relative relocations (`DT_RELACOUNT`).
    pub relacount: u64,
    /// Whether `DF_BIND_NOW`/`DF_1_NOW`/`DT_BIND_NOW` was requested.
    pub bind_now: bool,
    /// `DT_FLAGS`.
    pub flags: u64,
    /// `DT_FLAGS_1`.
    pub flags_1: u64,
    /// `DT_NEEDED` names, in order.
    pub needed: Vec<String>,
    /// `DT_SONAME`.
    pub soname: Option<String>,
    /// `DT_RPATH`/`DT_RUNPATH` components.
    pub runpath: Vec<String>,
}

/// One mapped object (the main image, the interpreter, or a shared library).
#[derive(Clone, Debug)]
pub struct Object {
    /// Display name: SONAME, file name, or `<main>`.
    pub name: String,
    /// File the object was read from, if any.
    pub path: Option<PathBuf>,
    /// Load bias added to every relative virtual address.
    pub base: GuestAddr,
    /// Absolute entry point.
    pub entry: GuestAddr,
    /// Absolute address of the program header table.
    pub phdr: GuestAddr,
    /// Size of one program header.
    pub phentsize: u16,
    /// Number of program headers.
    pub phnum: u16,
    /// Absolute end of the highest `PT_LOAD`.
    pub load_end: GuestAddr,
    /// Parsed dynamic section, if the object has one.
    pub dynamic: Option<Dynamic>,
    /// `PT_TLS`, if the object has thread-local storage.
    pub tls: Option<TlsSegment>,
    /// Offset of this object's TLS block from the thread pointer (0 until assigned).
    pub tls_offset: u64,
    /// 1-based module id used by `R_AARCH64_TLS_DTPMOD*`.
    pub module_id: u64,
    /// Address and length of the `PT_GNU_RELRO` range, if any.
    pub relro: Option<(GuestAddr, u64)>,
}

impl Object {
    /// Absolute address of a virtual address inside this object.
    pub fn addr(&self, vaddr: u64) -> GuestAddr {
        self.base.wrapping_add(vaddr)
    }
}

/// The program interpreter that was mapped from `PT_INTERP`.
#[derive(Clone, Debug)]
pub struct InterpInfo {
    /// Guest path from `PT_INTERP` (as written in the ELF).
    pub path: String,
    /// Host file the interpreter was read from.
    pub host_path: PathBuf,
    /// Load bias of the interpreter.
    pub base: GuestAddr,
    /// Interpreter entry point (`start_pc`).
    pub entry: GuestAddr,
}

/// Result of laying out an image in a [`VmSpace`], before the initial stack is built.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Load bias of the main image.
    pub base: GuestAddr,
    /// Entry point of the main image (what `AT_ENTRY` reports).
    pub entry: GuestAddr,
    /// First instruction to execute: the interpreter's entry for a dynamic image.
    pub start_pc: GuestAddr,
    /// Absolute program header table address of the main image.
    pub phdr: GuestAddr,
    /// Size of one program header of the main image.
    pub phentsize: u16,
    /// Number of program headers of the main image.
    pub phnum: u16,
    /// Page-aligned end of the main image, used as the initial program break.
    pub brk_base: GuestAddr,
    /// The interpreter, when one was mapped.
    pub interp: Option<InterpInfo>,
    /// Thread pointer to install in `TPIDR_EL0`, when TLS was set up here.
    pub tls_tp: Option<GuestAddr>,
    /// Objects mapped by the eager loader, in global-scope order (main first).
    pub objects: Vec<Object>,
}

impl Layout {
    /// `AT_BASE`: the interpreter load address, or zero when there is none.
    pub fn at_base(&self) -> GuestAddr {
        self.interp.as_ref().map(|interp| interp.base).unwrap_or(0)
    }

    /// Names of the loaded shared objects, for diagnostics.
    pub fn library_names(&self) -> Vec<String> {
        self.objects
            .iter()
            .skip(1)
            .map(|object| object.name.clone())
            .collect()
    }
}

/// Load a dynamic image into `mem`.
///
/// `main_base` is the preferred load address for an `ET_DYN` main image (ignored for
/// `ET_EXEC`). Nothing is mapped for the initial stack; the caller does that afterwards.
pub fn load(
    mem: &mut impl AddressSpace,
    bytes: &[u8],
    sysroot: Option<&Sysroot>,
    mode: LoadMode,
    main_base: GuestAddr,
    main_path: Option<&Path>,
) -> Result<Layout, UserError> {
    if !bytes.starts_with(&ELF_MAGIC) {
        return Err(UserError::NotElf);
    }
    let elf = ElfFile::parse(bytes)?;
    let base = match elf.e_type {
        ET_EXEC => 0,
        _ => main_base,
    };
    let mapped = map_object(mem, &elf, base, elf.e_type == ET_EXEC)?;
    let dynamic = parse_dynamic(mem, &mapped, &elf)?;
    let main = Object {
        name: String::from("<main>"),
        path: None,
        base: mapped.base,
        entry: mapped.base.wrapping_add(elf.entry),
        phdr: mapped.phdr,
        phentsize: elf.phentsize,
        phnum: elf.phnum,
        load_end: mapped.load_end,
        dynamic,
        tls: tls_segment(&elf),
        tls_offset: 0,
        module_id: 1,
        relro: mapped.relro,
    };

    let interp_requested = elf.interp_path().map(|path| path.to_vec());
    let use_interp = interp_requested.is_some() && mode == LoadMode::Interpreter;

    let mut objects = vec![main];

    if use_interp {
        let path = interp_requested.expect("PT_INTERP present");
        let guest_path = String::from_utf8_lossy(&path).into_owned();
        let sysroot = sysroot.ok_or_else(|| UserError::MissingSysroot(guest_path.clone()))?;
        let host_path = sysroot.resolve_interp(&path).ok_or_else(|| {
            UserError::MissingLibrary(format!(
                "interpreter {guest_path} not found in sysroot {}",
                sysroot.root().display()
            ))
        })?;
        let interpreter_bytes = crate::FileBytes::read(&host_path)
            .map_err(|error| UserError::io(host_path.display().to_string(), error))?;
        let interpreter_elf = ElfFile::parse(&interpreter_bytes)?;
        let interpreter_base = match interpreter_elf.e_type {
            ET_EXEC => 0,
            _ => INTERP_BASE,
        };
        let interpreter = map_object(
            mem,
            &interpreter_elf,
            interpreter_base,
            interpreter_elf.e_type == ET_EXEC,
        )?;
        let interp = InterpInfo {
            path: guest_path,
            host_path,
            base: interpreter.base,
            entry: interpreter.base.wrapping_add(interpreter_elf.entry),
        };
        let start_pc = interp.entry;
        return Ok(Layout {
            base: objects[0].base,
            entry: objects[0].entry,
            start_pc,
            phdr: objects[0].phdr,
            phentsize: objects[0].phentsize,
            phnum: objects[0].phnum,
            brk_base: align_up(objects[0].load_end, PAGE_SIZE)
                .ok_or(UserError::Malformed("image end overflows"))?,
            interp: Some(interp),
            tls_tp: None,
            objects,
        });
    }

    let main_origin = main_path.and_then(Path::parent).map(Path::to_path_buf);
    load_dependencies(mem, &mut objects, sysroot, main_origin.as_deref())?;
    // A single-object static PIE carrying IFUNC relocations also runs glibc's
    // `_dl_relocate_static_pie`. R_AARCH64_RELATIVE relocations are idempotent, but RELR ones are
    // not (their addend is the value already at the target), so RELR is left to the image in
    // that case. Everything else is applied here so that the image also works if it does not
    // self-relocate.
    let self_relocating = objects.len() == 1
        && match &objects[0].dynamic {
            Some(dynamic) => has_ifunc_relocation(mem, dynamic)?,
            None => false,
        };
    assign_tls_offsets(&mut objects)?;
    let policy = if objects.len() > 1 {
        RelocPolicy::Eager
    } else {
        RelocPolicy::SkipIfunc
    };
    for index in 0..objects.len() {
        relocate_object(mem, &objects, index, policy, !self_relocating)?;
    }
    let tls_tp = materialize_tls(mem, &objects)?;
    if !self_relocating {
        apply_relro(mem, &objects)?;
    }
    Ok(Layout {
        base: objects[0].base,
        entry: objects[0].entry,
        start_pc: objects[0].entry,
        phdr: objects[0].phdr,
        phentsize: objects[0].phentsize,
        phnum: objects[0].phnum,
        brk_base: align_up(objects[0].load_end, PAGE_SIZE)
            .ok_or(UserError::Malformed("image end overflows"))?,
        interp: None,
        tls_tp,
        objects,
    })
}

/// Map a static-PIE image and apply the relocations and TLS setup it needs.
///
/// This is [`load`] in [`LoadMode::Eager`] with the expectation that there is no interpreter;
/// kept as a named entry point because it is the common case for `-static-pie` guests.
pub fn load_static_pie(
    mem: &mut impl AddressSpace,
    bytes: &[u8],
    base: GuestAddr,
) -> Result<Layout, UserError> {
    load(mem, bytes, None, LoadMode::Eager, base, None)
}

// ---------------------------------------------------------------- object mapping

struct MappedObject {
    base: GuestAddr,
    load_end: GuestAddr,
    phdr: GuestAddr,
    relro: Option<(GuestAddr, u64)>,
}

fn tls_segment(elf: &ElfFile<'_>) -> Option<TlsSegment> {
    elf.tls_segment().map(|ph| TlsSegment {
        vaddr: ph.p_vaddr,
        filesz: ph.p_filesz,
        memsz: ph.p_memsz,
        align: ph.p_align.max(1),
    })
}

fn page_perms(flags: u32) -> Perms {
    let mut perms = Perms::NONE;
    if flags & PF_R != 0 {
        perms |= Perms::READ;
    }
    if flags & PF_W != 0 {
        perms |= Perms::WRITE;
    }
    if flags & PF_X != 0 {
        perms |= Perms::EXEC;
    }
    perms
}

fn segment_bounds(
    base: GuestAddr,
    ph: &ProgramHeader,
) -> Result<(GuestAddr, GuestAddr), UserError> {
    let start = base
        .checked_add(ph.p_vaddr)
        .ok_or(UserError::Malformed("segment virtual address overflows"))?;
    let end = start
        .checked_add(ph.p_memsz)
        .ok_or(UserError::Malformed("segment memory range overflows"))?;
    Ok((page_base(start), align_up(end, PAGE_SIZE).unwrap_or(end)))
}

fn map_object(
    mem: &mut impl AddressSpace,
    elf: &ElfFile<'_>,
    preferred: GuestAddr,
    fixed: bool,
) -> Result<MappedObject, UserError> {
    let loads: Vec<ProgramHeader> = elf
        .phdrs
        .iter()
        .filter(|ph| ph.p_type == PT_LOAD && ph.p_memsz != 0)
        .copied()
        .collect();
    if loads.is_empty() {
        return Err(UserError::Malformed("no PT_LOAD segments"));
    }
    let span = elf
        .load_span()
        .max(PAGE_SIZE)
        .checked_add(PAGE_SIZE)
        .ok_or(UserError::Malformed("image size overflows"))?;
    let align = elf.max_load_align().max(PAGE_SIZE);
    let mut candidate = if fixed {
        preferred
    } else {
        align_up(preferred, align).ok_or(UserError::Malformed("load address overflows"))?
    };

    for _attempt in 0..4096 {
        if !fixed {
            let fits = candidate >= GUEST_MIN
                && candidate
                    .checked_add(span)
                    .map(|end| end <= GUEST_MAX)
                    .unwrap_or(false)
                && range_free(mem, candidate, candidate + span);
            if !fits {
                candidate = align_up(candidate + span, align)
                    .ok_or(UserError::Malformed("load address overflows"))?;
                continue;
            }
        }
        match map_at(mem, elf, &loads, candidate) {
            Ok(()) => {
                return Ok(MappedObject {
                    base: candidate,
                    load_end: candidate
                        .checked_add(elf.end_vaddr())
                        .ok_or(UserError::Malformed("image end overflows"))?,
                    phdr: elf.phdr_addr(candidate),
                    relro: elf.relro_segment().map(|ph| {
                        (
                            page_base(candidate.wrapping_add(ph.p_vaddr)),
                            align_up((ph.p_vaddr & (PAGE_SIZE - 1)) + ph.p_memsz, PAGE_SIZE)
                                .unwrap_or(ph.p_memsz),
                        )
                    }),
                });
            }
            Err(UserError::Memory(error))
                if !fixed
                    && matches!(
                        error.kind,
                        MemErrorKind::MapConflict | MemErrorKind::BadAddress
                    ) =>
            {
                candidate = align_up(candidate + span, align)
                    .ok_or(UserError::Malformed("load address overflows"))?;
            }
            Err(other) => return Err(other),
        }
    }
    Err(UserError::Memory(rox_mem::MemError::new(
        preferred,
        MemErrorKind::OutOfMemory,
    )))
}

fn range_free(mem: &impl AddressSpace, start: GuestAddr, end: GuestAddr) -> bool {
    let mut page = start;
    while page < end {
        if mem.is_mapped(page) {
            return false;
        }
        page += PAGE_SIZE;
    }
    true
}

/// Map one object's `PT_LOAD` segments at `base`.
///
/// Every page is mapped writable first so segment data and zero fill can be written, then the
/// final permissions are applied per page. All file data is written before any BSS is zeroed so
/// that two segments sharing a page cannot clobber each other.
fn map_at(
    mem: &mut impl AddressSpace,
    elf: &ElfFile<'_>,
    loads: &[ProgramHeader],
    base: GuestAddr,
) -> Result<(), UserError> {
    let mut perm_map: std::collections::BTreeMap<GuestAddr, Perms> =
        std::collections::BTreeMap::new();
    let mut ranges = Vec::new();
    for ph in loads {
        let (first, last) = segment_bounds(base, ph)?;
        if first < GUEST_MIN || last > GUEST_MAX {
            return Err(UserError::Malformed(
                "PT_LOAD segment lies outside the guest address zone",
            ));
        }
        let mut page = first;
        while page < last {
            *perm_map.entry(page).or_insert(Perms::NONE) |= page_perms(ph.p_flags);
            page += PAGE_SIZE;
        }
        ranges.push((first, last));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(GuestAddr, GuestAddr)> = Vec::new();
    for (range_start, range_end) in ranges {
        match merged.last_mut() {
            Some((_, merged_end)) if range_start <= *merged_end => {
                *merged_end = (*merged_end).max(range_end);
            }
            _ => merged.push((range_start, range_end)),
        }
    }
    for (range_start, range_end) in &merged {
        mem.map_fixed_kind(
            *range_start,
            range_end - range_start,
            Perms::RW,
            VmaKind::Image,
        )?;
    }

    for ph in loads {
        let start = base
            .checked_add(ph.p_vaddr)
            .ok_or(UserError::Malformed("segment virtual address overflows"))?;
        if ph.p_memsz > ph.p_filesz {
            zero_fill(mem, start + ph.p_filesz, ph.p_memsz - ph.p_filesz)?;
        }
    }
    // When the image bytes are a mapped file and no two segments share a page, the pages a
    // segment's file data covers completely are mapped from the file (private, copy-on-write),
    // as the kernel loads a program; only the partial first and last pages are copied. The
    // result is byte-for-byte what copying gives, without a fault, zero fill and copy per page.
    let disjoint = pages_disjoint(&ranges_of(base, loads)?);
    let backing = crate::filemap::backing_file(elf.data).filter(|_| disjoint);
    for ph in loads {
        if ph.p_filesz == 0 {
            continue;
        }
        let start = base
            .checked_add(ph.p_vaddr)
            .ok_or(UserError::Malformed("segment virtual address overflows"))?;
        let begin = ph.p_offset as usize;
        let end = begin
            .checked_add(ph.p_filesz as usize)
            .ok_or(UserError::Malformed("segment file range overflows"))?;
        let src = elf.data.get(begin..end).ok_or(UserError::Malformed(
            "segment file range is outside the file",
        ))?;
        if let Some((fd, data_offset)) = backing
            && map_file_pages(mem, fd, data_offset + ph.p_offset, start, src)?
        {
            continue;
        }
        mem.write(start, src)?;
    }

    for (perms, run_start, run_end) in permission_runs(&perm_map) {
        mem.mprotect(run_start, run_end - run_start, perms)?;
    }
    Ok(())
}

/// The page ranges `[first, last)` of every segment, in segment order.
fn ranges_of(
    base: GuestAddr,
    loads: &[ProgramHeader],
) -> Result<Vec<(GuestAddr, GuestAddr)>, UserError> {
    loads.iter().map(|ph| segment_bounds(base, ph)).collect()
}

/// Whether no page belongs to two of the page ranges.
fn pages_disjoint(ranges: &[(GuestAddr, GuestAddr)]) -> bool {
    let mut sorted = ranges.to_vec();
    sorted.sort_unstable();
    sorted.windows(2).all(|pair| pair[0].1 <= pair[1].0)
}

/// Place the segment data `src` (file offset `file_offset`) at `start`, mapping the pages it
/// covers completely from `fd` and copying the partial pages at either end. Returns false,
/// having written nothing, when the file offset and the address are not congruent modulo the
/// page size, the data covers no whole page, or the space cannot map files.
fn map_file_pages(
    mem: &mut impl AddressSpace,
    fd: i32,
    file_offset: u64,
    start: GuestAddr,
    src: &[u8],
) -> Result<bool, UserError> {
    if file_offset % PAGE_SIZE != start % PAGE_SIZE {
        return Ok(false);
    }
    let Some(end) = start.checked_add(src.len() as u64) else {
        return Ok(false);
    };
    let Some(first) = align_up(start, PAGE_SIZE) else {
        return Ok(false);
    };
    let last = page_base(end);
    if last <= first {
        return Ok(false);
    }
    if !mem.map_file_private(first, last - first, fd, file_offset + (first - start))? {
        return Ok(false);
    }
    mem.write(start, &src[..(first - start) as usize])?;
    mem.write(last, &src[(last - start) as usize..])?;
    Ok(true)
}

fn zero_fill(mem: &mut impl AddressSpace, addr: GuestAddr, len: u64) -> Result<(), UserError> {
    const CHUNK: usize = 64 * 1024;
    let zeros = [0u8; CHUNK];
    let mut done = 0u64;
    while done < len {
        let n = (len - done).min(CHUNK as u64) as usize;
        mem.write(addr + done, &zeros[..n])?;
        done += n as u64;
    }
    Ok(())
}

fn permission_runs(
    page_perms: &std::collections::BTreeMap<GuestAddr, Perms>,
) -> Vec<(Perms, GuestAddr, GuestAddr)> {
    let mut runs = Vec::new();
    let mut current: Option<(Perms, GuestAddr, GuestAddr)> = None;
    for (&page, &perms) in page_perms {
        match current {
            Some((p, start, end)) if p == perms && page == end => {
                current = Some((p, start, page + PAGE_SIZE));
            }
            Some((p, start, end)) => {
                runs.push((p, start, end));
                current = Some((perms, page, page + PAGE_SIZE));
            }
            None => current = Some((perms, page, page + PAGE_SIZE)),
        }
    }
    if let Some(run) = current {
        runs.push(run);
    }
    runs
}

// ---------------------------------------------------------------- dynamic section

fn read_dynamic_entries(
    mem: &impl AddressSpace,
    start: GuestAddr,
    size: u64,
) -> Result<Vec<DynEntry>, UserError> {
    let mut entries = Vec::new();
    let mut offset = 0u64;
    while offset + 16 <= size {
        let tag = mem.read_u64(start + offset)? as i64;
        let value = mem.read_u64(start + offset + 8)?;
        entries.push(DynEntry { tag, value });
        if tag == DT_NULL {
            break;
        }
        offset += 16;
    }
    Ok(entries)
}

fn parse_dynamic(
    mem: &impl AddressSpace,
    mapped: &MappedObject,
    elf: &ElfFile<'_>,
) -> Result<Option<Dynamic>, UserError> {
    let Some(ph) = elf.phdrs.iter().find(|ph| ph.p_type == PT_DYNAMIC) else {
        return Ok(None);
    };
    let start = mapped.base.wrapping_add(ph.p_vaddr);
    let entries = read_dynamic_entries(mem, start, ph.p_memsz)?;
    let at = |tag: i64| dyn_value(&entries, tag);
    let absolute = |value: u64| mapped.base.wrapping_add(value);

    let mut dynamic = Dynamic {
        symtab: at(DT_SYMTAB).map(absolute).unwrap_or(0),
        strtab: at(DT_STRTAB).map(absolute).unwrap_or(0),
        strsz: at(DT_STRSZ).unwrap_or(0),
        syment: at(DT_SYMENT).unwrap_or(SYM_ENT_SIZE),
        gnu_hash: at(DT_GNU_HASH).map(absolute).unwrap_or(0),
        hash: at(DT_HASH).map(absolute).unwrap_or(0),
        rela: at(DT_RELA).map(absolute).unwrap_or(0),
        relasz: at(DT_RELASZ).unwrap_or(0),
        relaent: at(DT_RELAENT).unwrap_or(RELA_ENT_SIZE),
        jmprel: at(DT_JMPREL).map(absolute).unwrap_or(0),
        pltrelsz: at(DT_PLTRELSZ).unwrap_or(0),
        relr: at(DT_RELR).map(absolute).unwrap_or(0),
        relrsz: at(DT_RELRSZ).unwrap_or(0),
        relacount: at(DT_RELACOUNT).unwrap_or(0),
        flags: at(DT_FLAGS).unwrap_or(0),
        flags_1: at(DT_FLAGS_1).unwrap_or(0),
        ..Dynamic::default()
    };
    dynamic.bind_now = at(DT_BIND_NOW).is_some()
        || at(DT_PLTREL).is_some() && dynamic.flags & DF_BIND_NOW != 0
        || dynamic.flags_1 & DF_1_NOW != 0;
    if dynamic.syment == 0 {
        dynamic.syment = SYM_ENT_SIZE;
    }
    if dynamic.relaent == 0 {
        dynamic.relaent = RELA_ENT_SIZE;
    }
    if dynamic.strtab != 0 {
        for entry in &entries {
            if entry.tag == DT_NEEDED
                && let Some(name) = read_string(mem, dynamic.strtab, entry.value)?
            {
                dynamic.needed.push(name);
            }
            if entry.tag == DT_SONAME
                && let Some(name) = read_string(mem, dynamic.strtab, entry.value)?
            {
                dynamic.soname = Some(name);
            }
            if (entry.tag == DT_RUNPATH || entry.tag == DT_RPATH)
                && dynamic.runpath.is_empty()
                && let Some(path) = read_string(mem, dynamic.strtab, entry.value)?
            {
                dynamic.runpath.extend(
                    path.split(':')
                        .filter(|part| !part.is_empty())
                        .map(str::to_string),
                );
            }
        }
    }
    Ok(Some(dynamic))
}

fn read_string(
    mem: &impl AddressSpace,
    strtab: GuestAddr,
    offset: u64,
) -> Result<Option<String>, UserError> {
    let addr = strtab
        .checked_add(offset)
        .ok_or(UserError::Malformed("dynamic string offset overflows"))?;
    let mut bytes = Vec::new();
    for index in 0..MAX_STRING {
        let byte = mem.read_u8(addr + index as u64)?;
        if byte == 0 {
            return Ok(String::from_utf8(bytes).ok());
        }
        bytes.push(byte);
    }
    Err(UserError::Malformed("unterminated dynamic string"))
}

// ---------------------------------------------------------------- libraries

struct PendingLibrary {
    name: String,
    requester: String,
    runpath: Vec<String>,
    origin: Option<PathBuf>,
}

fn load_dependencies(
    mem: &mut impl AddressSpace,
    objects: &mut Vec<Object>,
    sysroot: Option<&Sysroot>,
    main_origin: Option<&Path>,
) -> Result<(), UserError> {
    let mut loaded: Vec<String> = vec![String::from("<main>")];
    let mut queue: VecDeque<PendingLibrary> = VecDeque::new();
    if let Some(dynamic) = &objects[0].dynamic {
        for name in &dynamic.needed {
            queue.push_back(PendingLibrary {
                name: name.clone(),
                requester: objects[0].name.clone(),
                runpath: dynamic.runpath.clone(),
                origin: main_origin.map(Path::to_path_buf),
            });
        }
    }
    while let Some(pending) = queue.pop_front() {
        if loaded.iter().any(|key| key == &pending.name) {
            continue;
        }
        if objects.len() >= MAX_LIBRARIES {
            return Err(UserError::DynLink(format!(
                "too many shared libraries (more than {MAX_LIBRARIES})"
            )));
        }
        let sysroot = sysroot.ok_or_else(|| UserError::MissingSysroot(pending.name.clone()))?;
        let host_path = sysroot
            .resolve_library(&pending.name, &pending.runpath, pending.origin.as_deref())
            .ok_or_else(|| {
                UserError::MissingLibrary(format!(
                    "{} (needed by {})",
                    pending.name, pending.requester
                ))
            })?;
        let bytes = crate::FileBytes::read(&host_path)
            .map_err(|error| UserError::io(host_path.display().to_string(), error))?;
        let elf = ElfFile::parse(&bytes)?;
        if elf.e_type != ET_DYN && elf.e_type != ET_EXEC {
            return Err(UserError::DynLink(format!(
                "{} is not a shared object (ELF type {})",
                pending.name, elf.e_type
            )));
        }
        let preferred = if elf.e_type == ET_EXEC {
            0
        } else {
            LIBRARY_BASE
        };
        let mapped = map_object(mem, &elf, preferred, elf.e_type == ET_EXEC)?;
        let dynamic = parse_dynamic(mem, &mapped, &elf)?;
        let key = dynamic
            .as_ref()
            .and_then(|dynamic| dynamic.soname.clone())
            .or_else(|| {
                host_path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| pending.name.clone());
        let needed: Vec<String> = dynamic
            .as_ref()
            .map(|dynamic| dynamic.needed.clone())
            .unwrap_or_default();
        let runpath = dynamic
            .as_ref()
            .map(|dynamic| dynamic.runpath.clone())
            .unwrap_or_default();
        let module_id = objects.len() as u64 + 1;
        let object = Object {
            name: key.clone(),
            path: Some(host_path.clone()),
            base: mapped.base,
            entry: mapped.base.wrapping_add(elf.entry),
            phdr: mapped.phdr,
            phentsize: elf.phentsize,
            phnum: elf.phnum,
            load_end: mapped.load_end,
            dynamic,
            tls: tls_segment(&elf),
            tls_offset: 0,
            module_id,
            relro: mapped.relro,
        };
        loaded.push(key.clone());
        loaded.push(pending.name.clone());
        let child_origin = host_path.parent().map(Path::to_path_buf);
        for name in needed {
            queue.push_back(PendingLibrary {
                name,
                requester: key.clone(),
                runpath: runpath.clone(),
                origin: child_origin.clone(),
            });
        }
        objects.push(object);
    }
    Ok(())
}

// ---------------------------------------------------------------- symbols

fn read_symbol(
    mem: &impl AddressSpace,
    dynamic: &Dynamic,
    index: u64,
) -> Result<Symbol, UserError> {
    if index >= MAX_SYMBOLS {
        return Err(UserError::Malformed("dynamic symbol index is out of range"));
    }
    let stride = dynamic.syment.max(SYM_ENT_SIZE);
    let addr = dynamic
        .symtab
        .checked_add(index * stride)
        .ok_or(UserError::Malformed("dynamic symbol address overflows"))?;
    Ok(Symbol {
        name: mem.read_u32(addr)?,
        info: mem.read_u8(addr + 4)?,
        other: mem.read_u8(addr + 5)?,
        shndx: mem.read_u16(addr + 6)?,
        value: mem.read_u64(addr + 8)?,
        size: mem.read_u64(addr + 16)?,
    })
}

fn symbol_name(
    mem: &impl AddressSpace,
    dynamic: &Dynamic,
    symbol: &Symbol,
) -> Result<Option<String>, UserError> {
    read_string(mem, dynamic.strtab, symbol.name as u64)
}

/// The SysV hash of a name, as used by `DT_HASH`.
pub fn elf_hash(name: &[u8]) -> u32 {
    let mut hash = 0u32;
    for &byte in name {
        hash = (hash << 4).wrapping_add(byte as u32);
        let high = hash & 0xf000_0000;
        if high != 0 {
            hash ^= high >> 24;
        }
        hash &= !high;
    }
    hash
}

/// The GNU hash of a name, as used by `DT_GNU_HASH`.
pub fn gnu_hash(name: &[u8]) -> u32 {
    let mut hash = 5381u32;
    for &byte in name {
        hash = hash.wrapping_mul(33).wrapping_add(byte as u32);
    }
    hash
}

fn gnu_lookup(
    mem: &impl AddressSpace,
    dynamic: &Dynamic,
    name: &[u8],
) -> Result<Option<Symbol>, UserError> {
    let header = dynamic.gnu_hash;
    let nbuckets = mem.read_u32(header)? as u64;
    let symoffset = mem.read_u32(header + 4)? as u64;
    let bloom_size = mem.read_u32(header + 8)? as u64;
    let bloom_shift = mem.read_u32(header + 12)?;
    if nbuckets == 0 || bloom_size == 0 {
        return Ok(None);
    }
    let bloom = header + 16;
    let buckets = bloom + bloom_size * 8;
    let chains = buckets + nbuckets * 4;
    let hash = gnu_hash(name);
    let word = mem.read_u64(bloom + (hash as u64 / 64 % bloom_size) * 8)?;
    let mask = (1u64 << (hash % 64)) | (1u64 << ((hash >> bloom_shift) % 64));
    if word & mask != mask {
        return Ok(None);
    }
    let mut index = mem.read_u32(buckets + (hash as u64 % nbuckets) * 4)? as u64;
    if index < symoffset {
        return Ok(None);
    }
    loop {
        if index >= MAX_SYMBOLS {
            return Err(UserError::Malformed(
                "GNU hash chain runs past the symbol table",
            ));
        }
        let chain = mem.read_u32(chains + (index - symoffset) * 4)?;
        if (chain | 1) == (hash | 1) {
            let symbol = read_symbol(mem, dynamic, index)?;
            if symbol_name(mem, dynamic, &symbol)?.as_deref()
                == Some(&String::from_utf8_lossy(name))
            {
                return Ok(Some(symbol));
            }
        }
        if chain & 1 != 0 {
            return Ok(None);
        }
        index += 1;
    }
}

fn sysv_lookup(
    mem: &impl AddressSpace,
    dynamic: &Dynamic,
    name: &[u8],
) -> Result<Option<Symbol>, UserError> {
    let header = dynamic.hash;
    let nbuckets = mem.read_u32(header)? as u64;
    let nchains = mem.read_u32(header + 4)? as u64;
    if nbuckets == 0 || nchains == 0 {
        return Ok(None);
    }
    let buckets = header + 8;
    let chains = buckets + nbuckets * 4;
    let hash = elf_hash(name) as u64;
    let mut index = mem.read_u32(buckets + (hash % nbuckets) * 4)? as u64;
    let mut guard = 0u64;
    while index != 0 {
        if index >= nchains || index >= MAX_SYMBOLS || guard > nchains {
            return Err(UserError::Malformed("SysV hash chain is malformed"));
        }
        let symbol = read_symbol(mem, dynamic, index)?;
        if symbol_name(mem, dynamic, &symbol)?.as_deref() == Some(&String::from_utf8_lossy(name)) {
            return Ok(Some(symbol));
        }
        index = mem.read_u32(chains + index * 4)? as u64;
        guard += 1;
    }
    Ok(None)
}

/// Look one name up in one object's dynamic symbol table through its hash table.
fn lookup_in_object(
    mem: &impl AddressSpace,
    dynamic: &Dynamic,
    name: &[u8],
) -> Result<Option<Symbol>, UserError> {
    if dynamic.symtab == 0 || dynamic.strtab == 0 {
        return Ok(None);
    }
    if dynamic.gnu_hash != 0 {
        return gnu_lookup(mem, dynamic, name);
    }
    if dynamic.hash != 0 {
        return sysv_lookup(mem, dynamic, name);
    }
    Err(UserError::DynLink(format!(
        "object has neither DT_GNU_HASH nor DT_HASH; cannot resolve `{}`",
        String::from_utf8_lossy(name)
    )))
}

/// A resolved symbol and the object that defines it.
#[derive(Clone, Copy, Debug)]
pub struct Resolution {
    /// Index into the object list.
    pub object: usize,
    /// The defining symbol.
    pub symbol: Symbol,
}

/// Resolve a name through the global scope, which is searched in load order.
///
/// `requester` is the index of the object whose relocation is being processed: local symbols
/// are only visible to their own object.
pub fn resolve(
    mem: &impl AddressSpace,
    objects: &[Object],
    requester: usize,
    name: &[u8],
) -> Result<Option<Resolution>, UserError> {
    for (index, object) in objects.iter().enumerate() {
        let Some(dynamic) = &object.dynamic else {
            continue;
        };
        let found = lookup_in_object(mem, dynamic, name)?;
        let Some(symbol) = found else {
            continue;
        };
        if !symbol.is_defined() {
            continue;
        }
        if symbol.bind() == STB_LOCAL && index != requester {
            continue;
        }
        return Ok(Some(Resolution {
            object: index,
            symbol,
        }));
    }
    Ok(None)
}

// ---------------------------------------------------------------- relocations

/// How to treat relocations that would require calling guest code.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RelocPolicy {
    /// Apply everything; reject IFUNC relocations.
    Eager,
    /// Skip `R_AARCH64_IRELATIVE`; the image is expected to self-relocate (static PIE).
    SkipIfunc,
}

fn has_ifunc_relocation(mem: &impl AddressSpace, dynamic: &Dynamic) -> Result<bool, UserError> {
    let scan = |start: GuestAddr, size: u64, stride: u64| -> Result<bool, UserError> {
        if start == 0 || size == 0 {
            return Ok(false);
        }
        let stride = stride.max(RELA_ENT_SIZE);
        let count = size / stride;
        for index in 0..count {
            let info = mem.read_u64(start + index * stride + 8)?;
            if info as u32 == R_AARCH64_IRELATIVE {
                return Ok(true);
            }
        }
        Ok(false)
    };
    if scan(dynamic.rela, dynamic.relasz, dynamic.relaent)? {
        return Ok(true);
    }
    scan(dynamic.jmprel, dynamic.pltrelsz, RELA_ENT_SIZE)
}

fn relocate_object(
    mem: &mut impl AddressSpace,
    objects: &[Object],
    index: usize,
    policy: RelocPolicy,
    run_relr: bool,
) -> Result<(), UserError> {
    let object = &objects[index];
    let Some(dynamic) = &object.dynamic else {
        return Ok(());
    };
    if dynamic.rela != 0 && dynamic.relasz != 0 {
        if dynamic.relaent < RELA_ENT_SIZE {
            return Err(UserError::Malformed("DT_RELAENT is too small"));
        }
        let count = dynamic.relasz / dynamic.relaent;
        for entry in 0..count {
            apply_rela_entry(
                mem,
                objects,
                index,
                dynamic.rela + entry * dynamic.relaent,
                policy,
            )?;
        }
    }
    if dynamic.jmprel != 0 && dynamic.pltrelsz != 0 {
        let count = dynamic.pltrelsz / RELA_ENT_SIZE;
        for entry in 0..count {
            apply_rela_entry(
                mem,
                objects,
                index,
                dynamic.jmprel + entry * RELA_ENT_SIZE,
                policy,
            )?;
        }
    }
    if run_relr && dynamic.relr != 0 && dynamic.relrsz != 0 {
        apply_relr(mem, object, dynamic.relr, dynamic.relrsz)?;
    }
    Ok(())
}

fn apply_rela_entry(
    mem: &mut impl AddressSpace,
    objects: &[Object],
    index: usize,
    at: GuestAddr,
    policy: RelocPolicy,
) -> Result<(), UserError> {
    let offset = mem.read_u64(at)?;
    let info = mem.read_u64(at + 8)?;
    let addend = mem.read_u64(at + 16)? as i64;
    let kind = info as u32;
    let sym_index = info >> 32;
    let object = &objects[index];
    let dst = object
        .base
        .checked_add(offset)
        .ok_or(UserError::Malformed("relocation target overflows"))?;

    // Resolve the referenced symbol (if any) through the global scope. A locally bound,
    // defined symbol is used directly because it cannot be preempted.
    let mut symbol = Symbol::default();
    let mut name: Option<String> = None;
    let mut resolution: Option<Resolution> = None;
    if sym_index != 0 {
        let dynamic = object.dynamic.as_ref().ok_or(UserError::Malformed(
            "relocation in an object without a dynamic section",
        ))?;
        symbol = read_symbol(mem, dynamic, sym_index)?;
        name = symbol_name(mem, dynamic, &symbol)?;
        if symbol.is_defined() && symbol.bind() == STB_LOCAL {
            resolution = Some(Resolution {
                object: index,
                symbol,
            });
        } else if let Some(symbol_name) = &name {
            resolution = resolve(mem, objects, index, symbol_name.as_bytes())?;
        } else if symbol.is_defined() {
            resolution = Some(Resolution {
                object: index,
                symbol,
            });
        }
    }

    let missing = || -> UserError {
        let display = name.clone().unwrap_or_else(|| String::from("?"));
        UserError::DynLink(format!(
            "undefined symbol `{display}` referenced by {}",
            object.name
        ))
    };

    let address = || -> Result<GuestAddr, UserError> {
        let Some(found) = resolution else {
            if sym_index == 0 || symbol.bind() == 2 {
                // No symbol, or an undefined weak symbol: resolves to zero.
                return Ok(0);
            }
            return Err(missing());
        };
        if found.symbol.kind() == STT_TLS {
            return Err(UserError::DynLink(format!(
                "TLS symbol `{}` used by a non-TLS relocation in {}",
                name.clone().unwrap_or_default(),
                object.name
            )));
        }
        let bias = if found.symbol.shndx == SHN_ABS {
            0
        } else {
            objects[found.object].base
        };
        Ok(bias.wrapping_add(found.symbol.value))
    };

    let tls_address = || -> Result<u64, UserError> {
        let Some(found) = resolution else {
            if sym_index == 0 || symbol.bind() == 2 {
                return Ok(object.tls_offset.wrapping_add(addend as u64));
            }
            return Err(missing());
        };
        Ok(objects[found.object]
            .tls_offset
            .wrapping_add(found.symbol.value)
            .wrapping_add(addend as u64))
    };

    match kind {
        R_AARCH64_NONE => {}
        R_AARCH64_RELATIVE => {
            mem.write_u64(dst, object.base.wrapping_add(addend as u64))?;
        }
        R_AARCH64_IRELATIVE => {
            if policy == RelocPolicy::Eager {
                return Err(UserError::UnsupportedRelocation(R_AARCH64_IRELATIVE));
            }
        }
        R_AARCH64_ABS64 => {
            let value = address()?;
            mem.write_u64(dst, value.wrapping_add(addend as u64))?;
        }
        R_AARCH64_ABS32 => {
            let value = address()?;
            mem.write_u32(dst, value.wrapping_add(addend as u64) as u32)?;
        }
        R_AARCH64_GLOB_DAT | R_AARCH64_JUMP_SLOT => {
            let value = address()?;
            mem.write_u64(dst, value.wrapping_add(addend as u64))?;
        }
        R_AARCH64_TLS_TPREL64 => {
            mem.write_u64(dst, tls_address()?)?;
        }
        R_AARCH64_TLS_TPREL32 => {
            mem.write_u32(dst, tls_address()? as u32)?;
        }
        R_AARCH64_TLS_DTPMOD64 => {
            let module = resolution
                .map(|found| objects[found.object].module_id)
                .unwrap_or(object.module_id);
            mem.write_u64(dst, module)?;
        }
        R_AARCH64_TLS_DTPMOD32 => {
            let module = resolution
                .map(|found| objects[found.object].module_id)
                .unwrap_or(object.module_id);
            mem.write_u32(dst, module as u32)?;
        }
        R_AARCH64_TLS_DTPREL64 => {
            let value = match resolution {
                Some(found) => found.symbol.value.wrapping_add(addend as u64),
                None => addend as u64,
            };
            mem.write_u64(dst, value)?;
        }
        R_AARCH64_TLS_DTPREL32 => {
            let value = match resolution {
                Some(found) => found.symbol.value.wrapping_add(addend as u64),
                None => addend as u64,
            };
            mem.write_u32(dst, value as u32)?;
        }
        other => return Err(UserError::UnsupportedRelocation(other)),
    }
    Ok(())
}

fn apply_relr(
    mem: &mut impl AddressSpace,
    object: &Object,
    start: GuestAddr,
    size: u64,
) -> Result<(), UserError> {
    let stride = 8u64;
    let count = size / stride;
    let mut cursor: GuestAddr = 0;
    for entry in 0..count {
        let value = mem.read_u64(start + entry * stride)?;
        if value & 1 == 0 {
            cursor = object.base.wrapping_add(value);
            mem.write_u64(cursor, object.base.wrapping_add(mem.read_u64(cursor)?))?;
            cursor = cursor.wrapping_add(8);
        } else {
            let mut bits = value >> 1;
            let mut bit = 0;
            while bit < 63 {
                if bits & 1 != 0 {
                    let addr = cursor + bit * 8;
                    mem.write_u64(addr, object.base.wrapping_add(mem.read_u64(addr)?))?;
                }
                bits >>= 1;
                bit += 1;
            }
            cursor = cursor.wrapping_add(63 * 8);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- TLS

fn assign_tls_offsets(objects: &mut [Object]) -> Result<(), UserError> {
    let mut offset = TCB_SIZE;
    for object in objects.iter_mut() {
        let Some(tls) = object.tls else {
            continue;
        };
        let align = tls.align.max(1);
        offset = align_up(offset, align).ok_or(UserError::Malformed("TLS layout overflows"))?;
        object.tls_offset = offset;
        offset = offset
            .checked_add(tls.memsz)
            .ok_or(UserError::Malformed("TLS layout overflows"))?;
    }
    Ok(())
}

/// Allocate the static TLS area, build the TCB and DTV, copy initialization images and return the
/// thread pointer to install in `TPIDR_EL0`.
///
/// Layout for one thread: `[TCB (16 bytes)][module 0 block][module 1 block]...`, thread pointer at
/// the start of the TCB, `TP+0` = DTV, `TP+8` = 0. The DTV has a generation counter at index 0, a
/// reserved slot at index 1, and one pointer per module from index 2 (glibc's `DTV_OFFSET` is 1).
fn materialize_tls(
    mem: &mut impl AddressSpace,
    objects: &[Object],
) -> Result<Option<GuestAddr>, UserError> {
    if !objects.iter().any(|object| object.tls.is_some()) {
        return Ok(None);
    }
    let end = objects
        .iter()
        .map(|object| object.tls_offset + object.tls.map(|tls| tls.memsz).unwrap_or(0))
        .max()
        .unwrap_or(TCB_SIZE);
    let size = align_up(end, PAGE_SIZE).ok_or(UserError::Malformed("TLS area overflows"))?;
    let area = mem.map_anon_kind(size, Perms::RW, VmaKind::Anonymous)?;
    let tp = area;

    let dtv_len = 8 * (2 + objects.len() as u64);
    let dtv_size = align_up(dtv_len, 16).ok_or(UserError::Malformed("TLS DTV overflows"))?;
    let dtv = mem.map_anon_kind(dtv_size, Perms::RW, VmaKind::Anonymous)?;
    mem.write_u64(dtv, 1)?;
    mem.write_u64(dtv + 8, 0)?;

    for (index, object) in objects.iter().enumerate() {
        let Some(tls) = object.tls else {
            continue;
        };
        let block = tp + object.tls_offset;
        mem.write_u64(dtv + 16 + index as u64 * 8, block)?;
        if tls.filesz > 0 {
            let mut init = vec![0u8; tls.filesz as usize];
            mem.read(object.base.wrapping_add(tls.vaddr), &mut init)?;
            mem.write(block, &init)?;
        }
    }
    mem.write_u64(tp, dtv)?;
    mem.write_u64(tp + 8, 0)?;
    Ok(Some(tp))
}

fn apply_relro(mem: &mut impl AddressSpace, objects: &[Object]) -> Result<(), UserError> {
    for object in objects {
        // A static executable has no dynamic section and no dynamic linker; glibc's own startup
        // writes __libc_stack_end in .data.rel.ro before it protects the RELRO range itself, so
        // the loader must leave those pages writable. Objects we relocate get ld.so behaviour.
        if object.dynamic.is_none() {
            continue;
        }
        if let Some((start, len)) = object.relro
            && len != 0
        {
            mem.mprotect(start, len, Perms::READ)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::*;
    use crate::elf::{STB_GLOBAL, STT_FUNC, STT_NOTYPE, STT_OBJECT};
    use crate::test_support::{DynImage, DynReloc, DynSym};
    use rox_mem::{Memory, VmSpace};

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rox-dynlink-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn global(kind: u8) -> u8 {
        (STB_GLOBAL << 4) | kind
    }

    fn sym(name: &'static str, value: u64, size: u64, kind: u8, shndx: u16) -> DynSym {
        DynSym {
            name,
            value,
            size,
            info: global(kind),
            shndx,
        }
    }

    #[allow(dead_code)]
    fn load_main(dir: &Path, image: DynImage) -> Result<Layout, UserError> {
        let bytes = image.build();
        let mut mem = VmSpace::new();
        load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
    }

    #[test]
    fn eager_relocations_and_static_tls() {
        let dir = temp_dir("eager");
        let library = DynImage {
            etype: ET_DYN,
            entry: 0x300,
            soname: Some(String::from("libdep.so")),
            symbols: vec![
                sym("dep_func", 0x300, 8, STT_FUNC, 1),
                sym("dep_data", 0x200, 4, STT_OBJECT, 1),
                sym("dep_tls", 0, 4, STT_TLS, 1),
            ],
            relocs: vec![DynReloc {
                offset: 0xb40,
                kind: R_AARCH64_TLS_TPREL64,
                sym: 3,
                addend: 0,
            }],
            tls: Some((vec![11, 0, 0, 0], 4)),
            ..DynImage::default()
        };
        std::fs::write(dir.join("libdep.so"), library.build()).unwrap();

        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            needed: vec![String::from("libdep.so")],
            runpath: vec![String::from("$ORIGIN")],
            symbols: vec![
                sym("dep_func", 0, 0, STT_FUNC, 0),
                sym("dep_data", 0, 0, STT_OBJECT, 0),
                sym("main_tls", 0, 4, STT_TLS, 1),
                sym("main_abs", 0x1234, 0, STT_NOTYPE, 0xfff1),
            ],
            relocs: vec![
                DynReloc {
                    offset: 0xb00,
                    kind: R_AARCH64_GLOB_DAT,
                    sym: 2,
                    addend: 0,
                },
                DynReloc {
                    offset: 0xb08,
                    kind: R_AARCH64_JUMP_SLOT,
                    sym: 1,
                    addend: 0,
                },
                DynReloc {
                    offset: 0xb10,
                    kind: R_AARCH64_ABS64,
                    sym: 4,
                    addend: 8,
                },
                DynReloc {
                    offset: 0xb18,
                    kind: R_AARCH64_RELATIVE,
                    sym: 0,
                    addend: 0x800,
                },
                DynReloc {
                    offset: 0xb20,
                    kind: R_AARCH64_TLS_TPREL64,
                    sym: 3,
                    addend: 4,
                },
                DynReloc {
                    offset: 0xb28,
                    kind: R_AARCH64_TLS_DTPMOD64,
                    sym: 3,
                    addend: 0,
                },
                DynReloc {
                    offset: 0xb30,
                    kind: R_AARCH64_TLS_DTPREL64,
                    sym: 3,
                    addend: 0,
                },
                DynReloc {
                    offset: 0xb38,
                    kind: R_AARCH64_TLS_TPREL32,
                    sym: 3,
                    addend: 8,
                },
            ],
            tls: Some((vec![7, 0, 0, 0], 0x10)),
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let layout = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap();

        assert_eq!(layout.base, crate::loader::DYN_BASE);
        assert_eq!(layout.objects.len(), 2);
        assert_eq!(layout.objects[1].name, "libdep.so");
        assert_eq!(layout.library_names(), vec![String::from("libdep.so")]);
        let lib_base = layout.objects[1].base;
        assert_eq!(lib_base, LIBRARY_BASE);
        let base = layout.base;

        assert_eq!(mem.read_u64(base + 0xb00).unwrap(), lib_base + 0x200);
        assert_eq!(mem.read_u64(base + 0xb08).unwrap(), lib_base + 0x300);
        assert_eq!(mem.read_u64(base + 0xb10).unwrap(), 0x1234 + 8);
        assert_eq!(mem.read_u64(base + 0xb18).unwrap(), base + 0x800);
        // Main's TLS block starts at TP+16, so an offset-0 TLS symbol at addend 4 is 20.
        assert_eq!(mem.read_u64(base + 0xb20).unwrap(), TCB_SIZE + 4);
        assert_eq!(mem.read_u64(base + 0xb28).unwrap(), 1);
        assert_eq!(mem.read_u64(base + 0xb30).unwrap(), 0);
        assert_eq!(mem.read_u32(base + 0xb38).unwrap(), (TCB_SIZE + 8) as u32);
        // The library's own TLS block is laid out after the main image's (16 + 16 bytes).
        assert_eq!(mem.read_u64(lib_base + 0xb40).unwrap(), 0x20);

        let tp = layout.tls_tp.expect("TLS thread pointer");
        assert_eq!(mem.read_u64(tp + 8).unwrap(), 0);
        assert_eq!(mem.read_u64(tp + TCB_SIZE).unwrap(), 7);
        assert_eq!(mem.read_u64(tp + 0x20).unwrap(), 11);
        let dtv = mem.read_u64(tp).unwrap();
        assert_ne!(dtv, 0);
        assert_eq!(mem.read_u64(dtv + 16).unwrap(), tp + TCB_SIZE);
        assert_eq!(mem.read_u64(dtv + 24).unwrap(), tp + 0x20);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn gnu_and_sysv_hash_tables_both_resolve() {
        let dir = temp_dir("hash");
        let gnu = DynImage {
            etype: ET_DYN,
            soname: Some(String::from("libgnu.so")),
            symbols: vec![sym("gnu_func", 0x220, 4, STT_FUNC, 1)],
            ..DynImage::default()
        };
        std::fs::write(dir.join("libgnu.so"), gnu.build()).unwrap();
        let sysv = DynImage {
            etype: ET_DYN,
            soname: Some(String::from("libsysv.so")),
            sysv_hash: true,
            symbols: vec![sym("sysv_func", 0x240, 4, STT_FUNC, 1)],
            ..DynImage::default()
        };
        std::fs::write(dir.join("libsysv.so"), sysv.build()).unwrap();
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            needed: vec![String::from("libgnu.so"), String::from("libsysv.so")],
            runpath: vec![String::from("$ORIGIN")],
            symbols: vec![
                sym("gnu_func", 0, 0, STT_FUNC, 0),
                sym("sysv_func", 0, 0, STT_FUNC, 0),
            ],
            relocs: vec![
                DynReloc {
                    offset: 0xb00,
                    kind: R_AARCH64_GLOB_DAT,
                    sym: 1,
                    addend: 0,
                },
                DynReloc {
                    offset: 0xb08,
                    kind: R_AARCH64_GLOB_DAT,
                    sym: 2,
                    addend: 0,
                },
            ],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let layout = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap();
        assert_eq!(layout.objects.len(), 3);
        let gnu_base = layout.objects[1].base;
        let sysv_base = layout.objects[2].base;
        assert_eq!(mem.read_u64(layout.base + 0xb00).unwrap(), gnu_base + 0x220);
        assert_eq!(
            mem.read_u64(layout.base + 0xb08).unwrap(),
            sysv_base + 0x240
        );
        // The public lookup API agrees with the relocation result.
        let found = resolve(&mem, &layout.objects, 0, b"gnu_func")
            .unwrap()
            .unwrap();
        assert_eq!(found.object, 1);
        assert_eq!(found.symbol.value, 0x220);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn relr_relocations_are_applied() {
        let dir = temp_dir("relr");
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            // First entry is a direct address, second is a bitmap with bit 0 set.
            relr: vec![0xb00, 3],
            patches: vec![
                (0xb00, 0x800u64.to_le_bytes().to_vec()),
                (0xb08, 0x900u64.to_le_bytes().to_vec()),
            ],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let layout = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap();
        assert_eq!(
            mem.read_u64(layout.base + 0xb00).unwrap(),
            layout.base + 0x800
        );
        assert_eq!(
            mem.read_u64(layout.base + 0xb08).unwrap(),
            layout.base + 0x900
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn static_pie_tls_layout_matches_variant_i() {
        let dir = temp_dir("tls");
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            symbols: vec![sym("tls_var", 0, 4, STT_TLS, 1)],
            relocs: vec![DynReloc {
                offset: 0xb00,
                kind: R_AARCH64_TLS_TPREL64,
                sym: 1,
                addend: 0,
            }],
            tls: Some((vec![0x2a, 0, 0, 0], 8)),
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let layout =
            load_static_pie(&mut mem, &bytes, crate::loader::DYN_BASE).unwrap_or_else(|_| {
                load(
                    &mut mem,
                    &bytes,
                    Some(&Sysroot::new(&dir)),
                    LoadMode::Eager,
                    crate::loader::DYN_BASE,
                    Some(&dir.join("main")),
                )
                .unwrap()
            });
        let tp = layout.tls_tp.expect("TLS thread pointer");
        assert_eq!(tp % PAGE_SIZE, 0);
        assert_eq!(mem.read_u64(tp + TCB_SIZE).unwrap(), 0x2a);
        assert_eq!(mem.read_u64(layout.base + 0xb00).unwrap(), TCB_SIZE);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn list_static_pie_is_not_used_twice() {
        let dir = temp_dir("tls2");
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            tls: Some((vec![1, 0, 0, 0], 8)),
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let layout = load_static_pie(&mut mem, &bytes, crate::loader::DYN_BASE).unwrap();
        assert_eq!(layout.objects.len(), 1);
        assert!(layout.interp.is_none());
        assert!(layout.tls_tp.is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_library_is_a_clear_error() {
        let dir = temp_dir("missing");
        let main = DynImage {
            etype: ET_DYN,
            needed: vec![String::from("libnope.so")],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let err = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Interpreter,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap_err();
        assert!(matches!(err, UserError::MissingLibrary(_)));
        assert!(format!("{err}").contains("libnope.so"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_sysroot_is_a_clear_error() {
        let dir = temp_dir("nosysroot");
        let main = DynImage {
            etype: ET_DYN,
            needed: vec![String::from("libnope.so")],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let err = load(
            &mut mem,
            &bytes,
            None,
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap_err();
        assert!(matches!(err, UserError::MissingSysroot(_)));
        assert!(format!("{err}").contains("ROX_SYSROOT"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn undefined_symbol_is_a_clear_error() {
        let dir = temp_dir("undef");
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            symbols: vec![sym("nope_func", 0, 0, STT_FUNC, 0)],
            relocs: vec![DynReloc {
                offset: 0xb00,
                kind: R_AARCH64_GLOB_DAT,
                sym: 1,
                addend: 0,
            }],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let err = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap_err();
        assert!(matches!(err, UserError::DynLink(_)));
        let message = format!("{err}");
        assert!(message.contains("undefined symbol"));
        assert!(message.contains("nope_func"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsupported_relocation_is_reported() {
        let dir = temp_dir("reloc");
        let main = DynImage {
            etype: ET_DYN,
            entry: 0xb00,
            relocs: vec![DynReloc {
                offset: 0xb00,
                kind: 9999,
                sym: 0,
                addend: 0,
            }],
            ..DynImage::default()
        };
        let bytes = main.build();
        let mut mem = VmSpace::new();
        let err = load(
            &mut mem,
            &bytes,
            Some(&Sysroot::new(&dir)),
            LoadMode::Eager,
            crate::loader::DYN_BASE,
            Some(&dir.join("main")),
        )
        .unwrap_err();
        assert!(matches!(err, UserError::UnsupportedRelocation(9999)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A program read through [`crate::FileBytes`] has the pages its segments cover completely
    /// mapped from the file, and the result is byte-for-byte the copying loader's: partial
    /// pages, the gap before a segment and the BSS read the same, and a store stays private.
    #[cfg(target_os = "linux")]
    #[test]
    fn file_backed_segments_match_the_copying_loader() {
        use crate::elf::{PF_R, PF_W, PF_X};
        use crate::test_support::{Seg, pie};
        use rox_mem::HostSpace;

        let pattern = |len: usize, seed: u8| -> Vec<u8> {
            (0..len)
                .map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed))
                .collect()
        };
        // The synthetic builder packs segments at 16-byte file offsets right after the three
        // program headers (the first at 0xf0), so these addresses are page-congruent with
        // their offsets: text covers pages 1 and 2 completely, data covers page 6 completely.
        let text = pattern(3 * 4096 + 100, 7);
        let data = pattern(2 * 4096 + 50, 99);
        let data_offset = (0xf0 + text.len() + 15) & !15;
        let data_vaddr = 0x5000 + (data_offset as u64 & 0xfff);
        let bytes = pie(
            0xf0,
            &[
                Seg::load(PF_R | PF_X, 0xf0, &text, text.len() as u64),
                Seg::load(PF_R | PF_W, data_vaddr, &data, data.len() as u64 + 0x1800),
            ],
        );
        let dir = temp_dir("filemap");
        let path = dir.join("prog");
        std::fs::write(&path, &bytes).unwrap();
        let mapped = crate::FileBytes::read(&path).unwrap();
        assert!(crate::filemap::backing_file(&mapped).is_some());

        let zone = 0x31_2340_0000;
        let mut host = HostSpace::with_zone(zone, zone + 0x20_0000);
        let elf = ElfFile::parse(&mapped).unwrap();
        let Ok(object) = map_object(&mut host, &elf, zone, false) else {
            // Something else owns the zone on this host; nothing to compare.
            return;
        };
        let mut copied = VmSpace::new();
        let reference = map_object(
            &mut copied,
            &ElfFile::parse(&bytes).unwrap(),
            0x40_0000,
            true,
        )
        .unwrap();
        let span = 0x9000usize;
        let mut a = vec![0u8; span];
        let mut b = vec![0u8; span];
        for page in (0..span).step_by(4096) {
            let base = page as u64;
            let in_host = host.read(object.base + base, &mut a[page..page + 4096]);
            let in_copy = copied.read(reference.base + base, &mut b[page..page + 4096]);
            assert_eq!(
                in_host.is_ok(),
                in_copy.is_ok(),
                "page {page:#x} mapped differently"
            );
        }
        assert!(a == b, "file-backed image differs from the copied one");

        // The full text pages really come from the file.
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        let start = format!("{:x}-", object.base + 0x1000);
        assert!(
            maps.lines()
                .any(|line| line.starts_with(&start) && line.ends_with(path.to_str().unwrap())),
            "text pages are not mapped from the file:\n{maps}"
        );
        // A store to a file-backed data page is private to the guest.
        host.write_u8(object.base + 0x6000, 0xee).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        drop(mapped);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn root_loader_detection_recognises_arm64_rootfs() {
        let dir = temp_dir("root_loader");
        assert!(!has_aarch64_loader(&dir));
        let lib = dir.join("lib");
        std::fs::create_dir_all(&lib).unwrap();
        std::fs::write(lib.join("ld-linux-aarch64.so.1"), b"").unwrap();
        assert!(has_aarch64_loader(&dir));
        let _ = std::fs::remove_dir_all(&dir);

        let musl_dir = temp_dir("root_loader_musl");
        let musl_lib = musl_dir.join("lib");
        std::fs::create_dir_all(&musl_lib).unwrap();
        std::fs::write(musl_lib.join("ld-musl-aarch64.so.1"), b"").unwrap();
        assert!(has_aarch64_loader(&musl_dir));
        let _ = std::fs::remove_dir_all(&musl_dir);
    }
}
