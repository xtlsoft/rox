//! ELF core dumps for fatal guest signals.
//!
//! A guest process that dies from a core-dumping signal (SIGQUIT, SIGILL, SIGTRAP, SIGABRT,
//! SIGBUS, SIGFPE, SIGSEGV, SIGXCPU, SIGXFSZ, SIGSYS) leaves an ELF ET_CORE file named by
//! RLIMIT_CORE and /proc/sys/kernel/core_pattern, exactly as the Linux kernel does. The file
//! carries one PT_NOTE segment with NT_PRSTATUS, NT_PRFPREG, NT_AUXV and NT_FILE and one
//! PT_LOAD segment for every writable guest VMA the coredump filter selects.
//!
//! # Scope
//!
//! Every live thread contributes an NT_PRSTATUS and an NT_PRFPREG, so a core from a
//! multi-threaded guest describes the threads that did not take the fatal signal too. A thread
//! whose SVE state is live also contributes NT_ARM_SVE (the user_sve_header followed by Z, P,
//! FFR, FPSR and FPCR), and a thread with PSTATE.ZA set contributes NT_ARM_ZA and NT_ARM_ZT.
//! NT_FILE is process-wide and is emitted once, after every thread's notes; it lists only the
//! main image's writable PT_LOAD mappings (the loader records them; separately loaded libraries
//! are not attributed). Piped core_pattern handlers are not run: a pattern that starts with '|'
//! produces no file. These are the bounded limits of the implementation.
//!
//! # Naming
//!
//! expand_pattern implements the core(5) specifiers %c, %d, %e, %E, %g, %h, %i, %I, %p, %P,
//! %s, %t and %u. The file is created with O_CREAT|O_EXCL and mode 0600. If that name already
//! exists (or is an existing directory or symlink), the kernel-compatible fallback is one retry
//! with ".pid" appended, so a pattern without %p still produces a fresh file on every crash
//! instead of overwriting the previous dump.

use std::ffi::OsStr;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::OpenOptionsExt;
use std::path::PathBuf;

use rox_mem::{AddressSpace, Memory, PAGE_SIZE, Vma, VmaKind};
use rox_state::CpuState;

/// RLIMIT_CORE is resource 4 on every Linux architecture.
pub const RLIMIT_CORE: usize = 4;

/// The kernel's default /proc/self/coredump_filter: anonymous private and shared pages, ELF
/// headers and private huge pages. File-backed private mappings are excluded, as on Linux.
pub const DEFAULT_COREDUMP_FILTER: u32 = 0x33;

/// Largest core this implementation writes when RLIMIT_CORE is unlimited.
///
/// A guest can map more than a terabyte of zero pages; the kernel writes all of it, but an
/// emulator doing the same would be a denial of service. The cap only affects an unlimited
/// limit; an explicit RLIMIT_CORE is always honoured exactly.
pub const MAX_CORE_BYTES: u64 = 256 * 1024 * 1024;

/// e_type of a core file.
pub const ET_CORE: u16 = 4;
/// e_machine of an AArch64 core.
pub const EM_AARCH64: u16 = 183;
/// PT_NOTE.
pub const PT_NOTE: u32 = 4;
/// PT_LOAD.
pub const PT_LOAD: u32 = 1;
/// PF_X.
pub const PF_X: u32 = 1;
/// PF_W.
pub const PF_W: u32 = 2;
/// PF_R.
pub const PF_R: u32 = 4;

/// NT_PRSTATUS: the general registers of one thread.
pub const NT_PRSTATUS: u32 = 1;
/// NT_PRFPREG: the FPSIMD registers of one thread.
pub const NT_PRFPREG: u32 = 2;
/// NT_AUXV: the process auxiliary vector.
pub const NT_AUXV: u32 = 6;
/// NT_FILE: the file-backed mappings, the ASCII tag "FILE".
pub const NT_FILE: u32 = 0x4649_4c45;
/// NT_ARM_SVE: the per-thread SVE register set.
pub const NT_ARM_SVE: u32 = 0x405;
/// NT_ARM_ZA: the per-thread SME ZA matrix.
pub const NT_ARM_ZA: u32 = 0x40c;
/// NT_ARM_ZT: the per-thread SME2 ZT0 table.
pub const NT_ARM_ZT: u32 = 0x40d;
/// SVE_PT_REGS_SVE: the SVE payload carries Z/P/FFR rather than an FPSIMD image.
pub const SVE_PT_REGS_SVE: u16 = 1;
/// sizeof(struct user_sve_header) and sizeof(struct user_za_header).
pub const SVE_HEADER_SIZE: usize = 16;
/// sizeof(struct user_za_header).
pub const ZA_HEADER_SIZE: usize = 16;
/// sizeof(struct user_zt_header).
pub const ZT_HEADER_SIZE: usize = 16;
/// Maximum SVE vector length in bytes, the value of user_sve_header::max_vl.
pub const SVE_MAX_VL: u16 = (rox_state::VL_MAX_BITS / 8) as u16;

/// Name of every Linux core note.
const CORE_NAME: &[u8] = b"CORE";

/// sizeof(struct elf_prstatus) on AArch64: 112 bytes of header and times, 34 general
/// registers, then pr_fpvalid, rounded up to the structure's 8-byte alignment.
pub const PRSTATUS_SIZE: usize = 392;
/// sizeof(struct user_fpsimd_state): 32 128-bit vector registers, fpsr, fpcr and two reserved
/// words.
pub const PRFPREG_SIZE: usize = 528;

/// One writable image mapping, recorded by the runner from the loaded program headers so that
/// NT_FILE can name the file each range came from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct CoreFileMapping {
    /// First guest address of the range.
    pub start: u64,
    /// One past the last guest address.
    pub end: u64,
    /// File offset the range maps.
    pub offset: u64,
    /// Guest path of the file.
    pub path: Vec<u8>,
}

/// One live thread's state, as the core notes report it.
///
/// The runner snapshots every live thread, not only the one that took the fatal signal, so a
/// multi-threaded core has one NT_PRSTATUS and one NT_PRFPREG per thread. The signal masks are
/// the thread's own, while the process identity and NT_FILE stay process-wide.
#[derive(Clone, Copy, Debug)]
pub struct CoreThread {
    /// Guest thread id, reported as pr_pid.
    pub tid: u32,
    /// Architectural state saved for this thread.
    pub cpu: CpuState,
    /// Pending signal mask reported by pr_sigpend.
    pub pending: u64,
    /// Blocked signal mask reported by pr_sighold.
    pub blocked: u64,
}

/// Everything the core writer needs that is not guest memory or the CPU state.
#[derive(Clone, Debug)]
pub struct CoreProcess<'a> {
    /// Guest process id.
    pub pid: u32,
    /// Parent process id.
    pub ppid: u32,
    /// Process group id.
    pub pgrp: u32,
    /// Session id.
    pub sid: u32,
    /// Real user id, reported by the %u specifier.
    pub uid: u32,
    /// Real group id, reported by the %g specifier.
    pub gid: u32,
    /// PR_SET_NAME/exec name, NUL padded.
    pub comm: &'a [u8],
    /// Guest path of the running image, for %E and NT_FILE.
    pub exe: Option<&'a [u8]>,
    /// The effective /proc/sys/kernel/core_pattern.
    pub pattern: &'a [u8],
    /// Soft RLIMIT_CORE in bytes.
    pub limit: u64,
    /// The process's /proc/self/coredump_filter.
    pub filter: u32,
    /// Auxiliary vector entries, including AT_NULL.
    pub auxv: &'a [(u64, u64)],
    /// Writable PT_LOAD mappings of the main image.
    pub files: &'a [CoreFileMapping],
    /// Every live thread, in thread-group order.
    pub threads: &'a [CoreThread],
    /// Whether the process's persona has the SVE register set, so each thread gets NT_ARM_SVE.
    pub sve: bool,
}

/// One PT_LOAD segment the writer is going to emit.
#[derive(Clone, Copy, Debug)]
struct Segment {
    vma: Vma,
    offset: u64,
    /// Bytes of the VMA present in the file; less than the VMA length only when RLIMIT_CORE
    /// truncates the last segment.
    file_size: u64,
}

impl Segment {
    const fn flags(self) -> u32 {
        let mut flags = PF_R | PF_W;
        if self.vma.perms.can_exec() {
            flags |= PF_X;
        }
        flags
    }
}

/// The process image's writable PT_LOAD mappings, read from the program header table the
/// loader left in guest memory.
///
/// phdr is the guest address of the table, phentsize/phnum describe it and base is the load
/// bias (zero for ET_EXEC). A table that cannot be read yields an empty list, which makes the
/// core's NT_FILE empty rather than failing the dump.
pub fn image_mappings(
    mem: &impl Memory,
    phdr: u64,
    phentsize: u16,
    phnum: u16,
    base: u64,
    path: &[u8],
) -> Vec<CoreFileMapping> {
    let mut out = Vec::new();
    if phentsize < 56 || phnum == 0 {
        return out;
    }
    for index in 0..u64::from(phnum) {
        let at = match phdr.checked_add(index.saturating_mul(u64::from(phentsize))) {
            Some(at) => at,
            None => break,
        };
        let p_type = match mem.read_u32(at) {
            Ok(value) => value,
            Err(_) => break,
        };
        if p_type != PT_LOAD {
            continue;
        }
        let Ok(flags) = mem.read_u32(at + 4) else {
            break;
        };
        if flags & PF_W == 0 {
            continue;
        }
        let (Ok(offset), Ok(vaddr), Ok(memsz)) = (
            mem.read_u64(at + 8),
            mem.read_u64(at + 16),
            mem.read_u64(at + 40),
        ) else {
            break;
        };
        if memsz == 0 {
            continue;
        }
        let Some(start) = base.checked_add(vaddr) else {
            continue;
        };
        let Some(end) = start.checked_add(memsz) else {
            continue;
        };
        out.push(CoreFileMapping {
            start,
            end,
            offset,
            path: path.to_vec(),
        });
    }
    out
}

/// Read the auxiliary vector at addr until AT_NULL, bounded so a corrupt stack cannot loop.
pub fn read_auxv(mem: &impl Memory, addr: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for index in 0..128u64 {
        let Some(at) = addr.checked_add(index * 16) else {
            break;
        };
        let (Ok(tag), Ok(value)) = (mem.read_u64(at), mem.read_u64(at + 8)) else {
            break;
        };
        out.push((tag, value));
        if tag == 0 {
            break;
        }
    }
    out
}

/// The host's /proc/sys/kernel/core_pattern with the trailing newline removed.
///
/// An unreadable or empty file falls back to "core", the kernel's default. The value is kept
/// verbatim otherwise, including a leading '|' for a piped handler; the writer refuses to run a
/// piped handler and produces no file in that case.
pub fn host_core_pattern() -> Vec<u8> {
    let mut pattern = std::fs::read("/proc/sys/kernel/core_pattern")
        .ok()
        .map(|bytes| trim_trailing_newline(&bytes))
        .unwrap_or_else(|| b"core".to_vec());
    if pattern.is_empty() {
        pattern = b"core".to_vec();
    }
    pattern
}

fn trim_trailing_newline(bytes: &[u8]) -> Vec<u8> {
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    bytes[..end].to_vec()
}

/// Values the core_pattern specifiers substitute.
#[derive(Clone, Copy, Debug)]
pub struct CoreNameArgs<'a> {
    /// %p, %P, %i and %I: the dumped process id.
    pub pid: u32,
    /// %u: the real user id.
    pub uid: u32,
    /// %g: the real group id.
    pub gid: u32,
    /// %s: the fatal signal.
    pub signo: i32,
    /// %t: seconds since the epoch.
    pub time_secs: u64,
    /// %e: the NUL-padded comm value.
    pub comm: &'a [u8],
    /// %E: the executable path, if known.
    pub exe: Option<&'a [u8]>,
    /// %c: the soft RLIMIT_CORE.
    pub limit: u64,
}

/// Expand one core_pattern into a file name, or None when no file should be written.
///
/// A leading '|' selects a piped handler, which this implementation does not run. An empty
/// pattern produces no file. A name longer than the kernel's 128-byte buffer produces no file
/// rather than a truncated path. Unknown specifiers are dropped, as core(5) documents.
pub fn expand_pattern(pattern: &[u8], args: &CoreNameArgs<'_>) -> Option<Vec<u8>> {
    if pattern.is_empty() || pattern[0] == b'|' {
        return None;
    }
    let hostname = host_hostname();
    let comm = comm_bytes(args.comm);
    let exe = args.exe.map(slash_to_bang).unwrap_or_default();
    let mut out = Vec::with_capacity(pattern.len() + 32);
    let mut index = 0;
    while index < pattern.len() {
        let byte = pattern[index];
        index += 1;
        if byte != b'%' {
            out.push(byte);
            continue;
        }
        let Some(&specifier) = pattern.get(index) else {
            break;
        };
        index += 1;
        match specifier {
            b'%' => out.push(b'%'),
            b'c' => out.extend_from_slice(args.limit.to_string().as_bytes()),
            b'd' => out.push(b'1'),
            b'e' => out.extend_from_slice(&comm),
            b'E' => out.extend_from_slice(&exe),
            b'g' => out.extend_from_slice(args.gid.to_string().as_bytes()),
            b'h' => out.extend_from_slice(&hostname),
            b'i' | b'I' | b'p' | b'P' => out.extend_from_slice(args.pid.to_string().as_bytes()),
            b's' => out.extend_from_slice(args.signo.to_string().as_bytes()),
            b't' => out.extend_from_slice(args.time_secs.to_string().as_bytes()),
            b'u' => out.extend_from_slice(args.uid.to_string().as_bytes()),
            // core(5): a % followed by any other character drops both.
            _ => {}
        }
    }
    if out.is_empty() || out.len() > 127 {
        return None;
    }
    Some(out)
}

fn comm_bytes(comm: &[u8]) -> Vec<u8> {
    let end = comm
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(comm.len());
    comm[..end.min(15)].to_vec()
}

fn slash_to_bang(path: &[u8]) -> Vec<u8> {
    path.iter()
        .map(|&byte| if byte == b'/' { b'!' } else { byte })
        .collect()
}

fn host_hostname() -> Vec<u8> {
    std::fs::read("/proc/sys/kernel/hostname")
        .ok()
        .map(|bytes| trim_trailing_newline(&bytes))
        .filter(|bytes| !bytes.is_empty())
        .unwrap_or_else(|| b"(none)".to_vec())
}

/// Whether a VMA belongs in the core under a coredump_filter.
///
/// The emulator has no shared mappings and only two backing kinds, so bit 0 (anonymous
/// private) covers anonymous memory, the heap and the stack, and bit 2 (file-backed private)
/// covers the loaded image. Every segment is writable; Linux only dumps writable mappings.
pub fn vma_selected(vma: &Vma, filter: u32) -> bool {
    if !vma.perms.can_write() || vma.is_empty() {
        return false;
    }
    let bit = match vma.kind {
        VmaKind::Image => 1 << 2,
        VmaKind::Anonymous | VmaKind::Heap | VmaKind::Stack => 1 << 0,
    };
    filter & bit != 0
}

/// Write a core file for a fatal signal and return its path.
///
/// Ok(None) means the dump was suppressed (RLIMIT_CORE zero, a piped or empty core_pattern, a
/// name that could not be created, or a limit too small for the header and notes). An Err is a
/// write failure after the file was created; the runner ignores it, as the kernel does.
pub fn write_core<S: AddressSpace>(
    mem: &S,
    process: &CoreProcess<'_>,
    signo: i32,
    now_ns: u128,
    started_ns: u128,
) -> io::Result<Option<PathBuf>> {
    if process.limit == 0 {
        return Ok(None);
    }
    let limit = process.limit.min(MAX_CORE_BYTES);
    let name = match expand_pattern(
        process.pattern,
        &CoreNameArgs {
            pid: process.pid,
            uid: process.uid,
            gid: process.gid,
            signo,
            time_secs: u64::try_from(now_ns / 1_000_000_000).unwrap_or(u64::MAX),
            comm: process.comm,
            exe: process.exe,
            limit: process.limit,
        },
    ) {
        Some(name) => name,
        None => return Ok(None),
    };

    let notes = build_notes(mem, process, signo, now_ns, started_ns);
    let (segments, phnum) = plan_segments(mem, process.filter, limit, notes.len());
    let note_offset = 64 + 56 * u64::from(phnum);
    let data_start = align_up(note_offset + notes.len() as u64, PAGE_SIZE);
    if limit < note_offset + notes.len() as u64 {
        return Ok(None);
    }

    let Some((file, path)) = create_core_file(&name, process.pid)? else {
        return Ok(None);
    };
    let mut out = BufWriter::new(file);
    let mut header = vec![0u8; 64 + 56 * usize::from(phnum)];
    fill_header(&mut header, phnum);
    fill_phdr(
        &mut header[64..],
        0,
        PT_NOTE,
        0,
        note_offset,
        0,
        notes.len() as u64,
        notes.len() as u64,
        4,
    );
    for (index, segment) in segments.iter().enumerate() {
        fill_phdr(
            &mut header[64..],
            index + 1,
            PT_LOAD,
            segment.flags(),
            segment.offset,
            segment.vma.start,
            segment.file_size,
            segment.vma.len(),
            PAGE_SIZE,
        );
    }
    out.write_all(&header)?;
    out.write_all(&notes)?;
    if !segments.is_empty() {
        let written = note_offset + notes.len() as u64;
        if data_start > written {
            out.write_all(&vec![0u8; (data_start - written) as usize])?;
        }
    }
    for segment in &segments {
        copy_vma(mem, segment, &mut out)?;
    }
    out.flush()?;
    Ok(Some(path))
}

/// Choose the segments and lay out their file offsets under a size limit.
///
/// A limit smaller than the header and notes suppresses the dump, matching the kernel's
/// min_coredump check; a finite limit that cuts a segment short keeps its full p_memsz so the
/// ELF stays well formed.
fn plan_segments<S: AddressSpace>(
    mem: &S,
    filter: u32,
    limit: u64,
    notes_len: usize,
) -> (Vec<Segment>, u16) {
    let phnum = 1 + mem
        .vmas()
        .iter()
        .filter(|vma| vma_selected(vma, filter))
        .count()
        .min(u16::MAX as usize - 1);
    let note_offset = 64 + 56 * phnum as u64;
    let data_start = align_up(note_offset + notes_len as u64, PAGE_SIZE);
    let mut segments = Vec::new();
    if limit < note_offset + notes_len as u64 {
        return (segments, phnum as u16);
    }
    let mut offset = data_start;
    for vma in mem.vmas() {
        if !vma_selected(vma, filter) {
            continue;
        }
        if segments.len() >= u16::MAX as usize - 1 {
            break;
        }
        let Some(aligned) = align_up_checked(offset, PAGE_SIZE) else {
            break;
        };
        offset = aligned;
        let available = limit.saturating_sub(offset);
        if available == 0 {
            break;
        }
        let file_size = vma.len().min(available);
        segments.push(Segment {
            vma: *vma,
            offset,
            file_size,
        });
        offset += file_size;
        if file_size < vma.len() {
            break;
        }
    }
    (segments, phnum as u16)
}

fn align_up(value: u64, align: u64) -> u64 {
    (value + align - 1) & !(align - 1)
}

fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    value
        .checked_add(align - 1)
        .map(|value| value & !(align - 1))
}

fn fill_header(header: &mut [u8], phnum: u16) {
    header[..4].copy_from_slice(b"\x7fELF");
    header[4] = 2; // ELFCLASS64
    header[5] = 1; // ELFDATA2LSB
    header[6] = 1; // EV_CURRENT
    header[7] = 0; // ELFOSABI_SYSV
    put_u16(header, 16, ET_CORE);
    put_u16(header, 18, EM_AARCH64);
    put_u32(header, 20, 1);
    put_u64(header, 24, 0); // e_entry
    put_u64(header, 32, 64); // e_phoff
    put_u64(header, 40, 0); // e_shoff
    put_u32(header, 48, 0); // e_flags
    put_u16(header, 52, 64); // e_ehsize
    put_u16(header, 54, 56); // e_phentsize
    put_u16(header, 56, phnum);
    put_u16(header, 58, 0); // e_shentsize
    put_u16(header, 60, 0); // e_shnum
    put_u16(header, 62, 0); // e_shstrndx
}

#[allow(clippy::too_many_arguments)]
fn fill_phdr(
    table: &mut [u8],
    index: usize,
    kind: u32,
    flags: u32,
    offset: u64,
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    align: u64,
) {
    let at = index * 56;
    put_u32(table, at, kind);
    put_u32(table, at + 4, flags);
    put_u64(table, at + 8, offset);
    put_u64(table, at + 16, vaddr);
    put_u64(table, at + 24, 0); // p_paddr
    put_u64(table, at + 32, filesz);
    put_u64(table, at + 40, memsz);
    put_u64(table, at + 48, align);
}

fn build_notes<S: AddressSpace>(
    mem: &S,
    process: &CoreProcess<'_>,
    signo: i32,
    now_ns: u128,
    started_ns: u128,
) -> Vec<u8> {
    let utime_ns = now_ns.saturating_sub(started_ns);
    let mut out = Vec::new();
    for thread in process.threads {
        push_note(
            &mut out,
            NT_PRSTATUS,
            &prstatus(thread, process, signo, utime_ns),
        );
        push_note(&mut out, NT_PRFPREG, &prfpreg(&thread.cpu));
        if process.sve {
            push_note(&mut out, NT_ARM_SVE, &sve_note(&thread.cpu));
        }
        if thread.cpu.za_enabled() {
            push_note(&mut out, NT_ARM_ZA, &za_note(&thread.cpu));
            push_note(&mut out, NT_ARM_ZT, &zt_note(&thread.cpu));
        }
    }
    // NT_AUXV and NT_FILE describe the whole process, not one thread, so they follow every
    // thread's notes exactly once. Their presence therefore does not depend on which thread
    // happened to take the fatal signal.
    push_note(&mut out, NT_AUXV, &auxv_bytes(process.auxv));
    push_note(
        &mut out,
        NT_FILE,
        &nt_file(mem, process.files, process.filter),
    );
    out
}

fn prstatus(thread: &CoreThread, process: &CoreProcess<'_>, signo: i32, utime_ns: u128) -> Vec<u8> {
    let cpu = &thread.cpu;
    let mut desc = vec![0u8; PRSTATUS_SIZE];
    put_u32(&mut desc, 0, signo as u32); // pr_info.si_signo
    put_u32(&mut desc, 4, 0); // pr_info.si_code
    put_u32(&mut desc, 8, 0); // pr_info.si_errno
    put_u16(&mut desc, 12, signo as u16); // pr_cursig
    put_u64(&mut desc, 16, thread.pending); // pr_sigpend
    put_u64(&mut desc, 24, thread.blocked); // pr_sighold
    put_u32(&mut desc, 32, thread.tid); // pr_pid
    put_u32(&mut desc, 36, process.ppid); // pr_ppid
    put_u32(&mut desc, 40, process.pgrp); // pr_pgrp
    put_u32(&mut desc, 44, process.sid); // pr_sid
    put_timeval(&mut desc, 48, utime_ns);
    // pr_stime, pr_cutime and pr_cstime stay zero: user-mode time is all user time.
    for (index, value) in cpu.x.iter().enumerate() {
        put_u64(&mut desc, 112 + index * 8, *value);
    }
    put_u64(&mut desc, 112 + 31 * 8, cpu.sp);
    put_u64(&mut desc, 112 + 32 * 8, cpu.pc);
    put_u64(
        &mut desc,
        112 + 33 * 8,
        crate::signal::pstate_from_nzcv(cpu.nzcv),
    );
    put_u32(&mut desc, 384, 1); // pr_fpvalid
    desc
}

fn put_timeval(out: &mut [u8], offset: usize, nanos: u128) {
    let seconds = (nanos / 1_000_000_000) as u64;
    let micros = ((nanos % 1_000_000_000) / 1_000) as u64;
    put_u64(out, offset, seconds);
    put_u64(out, offset + 8, micros);
}

fn prfpreg(cpu: &CpuState) -> Vec<u8> {
    let mut desc = vec![0u8; PRFPREG_SIZE];
    for (index, value) in cpu.v.iter().enumerate() {
        desc[index * 16..index * 16 + 16].copy_from_slice(&value.to_le_bytes());
    }
    put_u32(&mut desc, 512, cpu.fpsr);
    put_u32(&mut desc, 516, cpu.fpcr);
    desc
}

/// Align a byte count to the 16-byte boundary the SVE/ZA register payloads use.
fn align16(value: usize) -> usize {
    (value + 15) & !15
}

/// The offsets of the SVE payload inside struct user_sve_header, in bytes from the header.
#[derive(Clone, Copy, Debug)]
struct SveLayout {
    vl: usize,
    z: usize,
    p: usize,
    ffr: usize,
    fpsr: usize,
    fpcr: usize,
    total: usize,
}

impl SveLayout {
    /// Lay out one SVE regset for a vector length in bytes, exactly as SVE_PT_* computes it.
    fn new(vl: usize) -> SveLayout {
        let z = SVE_HEADER_SIZE;
        let p = z + 32 * vl;
        let ffr = p + 16 * (vl / 8);
        let fpsr = align16(ffr + vl / 8);
        let fpcr = fpsr + 4;
        let total = align16(fpcr + 4);
        SveLayout {
            vl,
            z,
            p,
            ffr,
            fpsr,
            fpcr,
            total,
        }
    }
}

/// Copy the low `bytes` bytes of a predicate register in the endianness-invariant bit order.
fn predicate_bytes(pred: rox_state::PReg, bytes: usize) -> Vec<u8> {
    (0..bytes)
        .map(|index| (pred.words[index / 8] >> ((index % 8) * 8)) as u8)
        .collect()
}

/// NT_ARM_SVE: struct user_sve_header followed by Z, P, FFR, FPSR and FPCR at the live VL.
fn sve_note(cpu: &CpuState) -> Vec<u8> {
    let layout = SveLayout::new((cpu.vl_bits() / 8) as usize);
    let mut desc = vec![0u8; layout.total];
    put_u32(&mut desc, 0, layout.total as u32); // size
    put_u32(
        &mut desc,
        4,
        SveLayout::new(usize::from(SVE_MAX_VL)).total as u32,
    ); // max_size
    put_u16(&mut desc, 8, layout.vl as u16); // vl
    put_u16(&mut desc, 10, SVE_MAX_VL); // max_vl
    put_u16(&mut desc, 12, SVE_PT_REGS_SVE); // flags
    let vq_bytes = layout.vl / 8;
    for (index, value) in cpu.z.iter().enumerate() {
        let bytes = value.to_bytes();
        let at = layout.z + index * layout.vl;
        desc[at..at + layout.vl].copy_from_slice(&bytes[..layout.vl]);
    }
    for (index, pred) in cpu.p.iter().enumerate() {
        let at = layout.p + index * vq_bytes;
        desc[at..at + vq_bytes].copy_from_slice(&predicate_bytes(*pred, vq_bytes));
    }
    desc[layout.ffr..layout.ffr + vq_bytes].copy_from_slice(&predicate_bytes(
        cpu.ffr.with_bits(cpu.pred_bits()),
        vq_bytes,
    ));
    put_u32(&mut desc, layout.fpsr, cpu.fpsr);
    put_u32(&mut desc, layout.fpcr, cpu.fpcr);
    desc
}

/// NT_ARM_ZA: struct user_za_header followed by the SVL x SVL ZA matrix, row-major.
fn za_note(cpu: &CpuState) -> Vec<u8> {
    let vl = rox_state::SVL_BYTES as usize;
    let total = ZA_HEADER_SIZE + rox_state::ZA_BYTES;
    let mut desc = vec![0u8; total];
    put_u32(&mut desc, 0, total as u32); // size
    put_u32(&mut desc, 4, total as u32); // max_size
    put_u16(&mut desc, 8, vl as u16); // vl
    put_u16(&mut desc, 10, vl as u16); // max_vl
    // flags stays zero: the ZA payload is the byte matrix, not the ZA64 element view.
    desc[ZA_HEADER_SIZE..].copy_from_slice(&cpu.za.bytes);
    desc
}

/// NT_ARM_ZT: struct user_zt_header followed by the 64-byte ZT0 table.
fn zt_note(cpu: &CpuState) -> Vec<u8> {
    let total = ZT_HEADER_SIZE + rox_state::ZT0_BYTES;
    let mut desc = vec![0u8; total];
    put_u64(&mut desc, 0, total as u64); // size
    put_u64(&mut desc, 8, total as u64); // max_size
    desc[ZT_HEADER_SIZE..].copy_from_slice(&cpu.zt0.bytes);
    desc
}

fn auxv_bytes(auxv: &[(u64, u64)]) -> Vec<u8> {
    let mut out = Vec::with_capacity((auxv.len() + 1) * 16);
    let mut terminated = false;
    for (tag, value) in auxv {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
        terminated = *tag == 0;
    }
    if !terminated {
        out.extend_from_slice(&[0u8; 16]);
    }
    out
}

fn nt_file<S: AddressSpace>(mem: &S, files: &[CoreFileMapping], filter: u32) -> Vec<u8> {
    let ranges: Vec<(u64, u64)> = mem
        .vmas()
        .iter()
        .filter(|vma| vma_selected(vma, filter))
        .map(|vma| (vma.start, vma.end))
        .collect();
    let included: Vec<&CoreFileMapping> = files
        .iter()
        .filter(|mapping| {
            ranges
                .iter()
                .any(|&(start, end)| mapping.start < end && mapping.end > start)
        })
        .collect();
    let mut desc = Vec::new();
    desc.extend_from_slice(&(included.len() as u64).to_le_bytes());
    desc.extend_from_slice(&PAGE_SIZE.to_le_bytes());
    for mapping in &included {
        desc.extend_from_slice(&mapping.start.to_le_bytes());
        desc.extend_from_slice(&mapping.end.to_le_bytes());
        desc.extend_from_slice(&mapping.offset.to_le_bytes());
    }
    for mapping in &included {
        desc.extend_from_slice(&mapping.path);
        desc.push(0);
    }
    while !desc.len().is_multiple_of(4) {
        desc.push(0);
    }
    desc
}

fn push_note(out: &mut Vec<u8>, kind: u32, desc: &[u8]) {
    out.extend_from_slice(&5u32.to_le_bytes()); // namesz includes the NUL
    out.extend_from_slice(&(desc.len() as u32).to_le_bytes());
    out.extend_from_slice(&kind.to_le_bytes());
    out.extend_from_slice(CORE_NAME);
    out.push(0);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
    out.extend_from_slice(desc);
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn copy_vma<S: AddressSpace>(mem: &S, segment: &Segment, out: &mut impl Write) -> io::Result<()> {
    let mut done = 0u64;
    while done < segment.file_size {
        let chunk = (segment.file_size - done).min(PAGE_SIZE);
        let addr = segment.vma.start + done;
        let mut page = [0u8; PAGE_SIZE as usize];
        let slice = &mut page[..chunk as usize];
        if mem.read(addr, slice).is_err() {
            // A sparse anonymous page is zero in the guest; the host may not hold a page for it.
            slice.fill(0);
        }
        out.write_all(slice)?;
        done += chunk;
    }
    Ok(())
}

fn create_core_file(name: &[u8], pid: u32) -> io::Result<Option<(File, PathBuf)>> {
    let path = PathBuf::from(OsStr::from_bytes(name));
    match open_exclusive(&path) {
        Ok(file) => Ok(Some((file, path))),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            // Linux's fallback for a name that already exists and has no %p: append ".pid".
            let mut fallback = name.to_vec();
            fallback.extend_from_slice(b".");
            fallback.extend_from_slice(pid.to_string().as_bytes());
            let path = PathBuf::from(OsStr::from_bytes(&fallback));
            match open_exclusive(&path) {
                Ok(file) => Ok(Some((file, path))),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(None),
                Err(error) => Err(error),
            }
        }
        Err(error) => Err(error),
    }
}

fn open_exclusive(path: &PathBuf) -> io::Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(path)
}

fn put_u16(out: &mut [u8], offset: usize, value: u16) {
    out[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn put_u32(out: &mut [u8], offset: usize, value: u32) {
    out[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(out: &mut [u8], offset: usize, value: u64) {
    out[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use rox_mem::Perms;

    const ONE_THREAD: [CoreThread; 1] = [CoreThread {
        tid: 4321,
        cpu: CpuState::new(),
        pending: 0,
        blocked: 0,
    }];

    fn sample_process<'a>(
        pattern: &'a [u8],
        limit: u64,
        auxv: &'a [(u64, u64)],
    ) -> CoreProcess<'a> {
        CoreProcess {
            pid: 4321,
            ppid: 1,
            pgrp: 4321,
            sid: 4321,
            uid: 1000,
            gid: 1000,
            comm: b"unit\0\0\0\0\0\0\0\0\0\0\0\0",
            exe: Some(b"/tmp/unit"),
            pattern,
            limit,
            filter: DEFAULT_COREDUMP_FILTER,
            auxv,
            files: &[],
            threads: &ONE_THREAD,
            sve: false,
        }
    }

    fn temp_core_dir(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rox-core-unit-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn u16_at(bytes: &[u8], at: usize) -> u16 {
        u16::from_le_bytes(bytes[at..at + 2].try_into().unwrap())
    }

    fn u32_at(bytes: &[u8], at: usize) -> u32 {
        u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
    }

    fn u64_at(bytes: &[u8], at: usize) -> u64 {
        u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
    }

    #[test]
    fn a_finite_rlimit_core_truncates_the_last_segment_but_keeps_its_memsz() {
        let dir = temp_core_dir("limit");
        let pattern = format!("{}/core.%p", dir.display());
        let mut mem = rox_mem::VmSpace::new();
        mem.map_fixed(0x10_0000, PAGE_SIZE, Perms::RW).unwrap();
        mem.map_fixed(0x20_0000, PAGE_SIZE, Perms::RW).unwrap();
        mem.write(0x10_0000, b"first-page").unwrap();
        let auxv = [(6u64, 4096u64), (0, 0)];
        let process = sample_process(pattern.as_bytes(), 6144, &auxv);
        let path = write_core(&mem, &process, 11, 10_000_000_000, 0)
            .unwrap()
            .expect("a dump under the limit");
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() as u64 <= process.limit);
        assert_eq!(&bytes[..4], b"\x7fELF");
        assert_eq!(u16_at(&bytes, 16), ET_CORE);
        let phnum = u16_at(&bytes, 56) as usize;
        let mut truncated = 0;
        for index in 0..phnum {
            let at = 64 + index * 56;
            if u32_at(&bytes, at) == PT_LOAD {
                let filesz = u64_at(&bytes, at + 32);
                let memsz = u64_at(&bytes, at + 40);
                assert!(filesz <= memsz);
                if filesz < memsz {
                    truncated += 1;
                    assert_eq!(memsz, PAGE_SIZE);
                }
            }
        }
        assert_eq!(truncated, 1, "the limit must cut exactly the last segment");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_planned_segment_starts_at_its_recorded_file_offset() {
        let dir = temp_core_dir("offsets");
        let pattern = format!("{}/core", dir.display());
        let mut mem = rox_mem::VmSpace::new();
        for page in 0..80u64 {
            // A page-sized gap keeps every mapping a separate VMA instead of merging.
            let addr = 0x10_0000 + page * 2 * PAGE_SIZE;
            mem.map_fixed(addr, PAGE_SIZE, Perms::RW).unwrap();
            mem.write(addr, &[(page as u8).wrapping_add(1)]).unwrap();
        }
        let auxv = [(6u64, 4096u64), (0, 0)];
        let process = sample_process(pattern.as_bytes(), 100 * 1024, &auxv);
        let path = write_core(&mem, &process, 11, 0, 0)
            .unwrap()
            .expect("a dump under the limit");
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() as u64 <= process.limit);
        let phnum = u16_at(&bytes, 56) as usize;
        assert_eq!(phnum, 81, "one note plus every selected VMA");
        let mut loads = 0;
        for index in 1..phnum {
            let at = 64 + index * 56;
            if u32_at(&bytes, at) != PT_LOAD {
                continue;
            }
            let offset = u64_at(&bytes, at + 8) as usize;
            let vaddr = u64_at(&bytes, at + 16);
            let filesz = u64_at(&bytes, at + 32) as usize;
            assert!(offset + filesz <= bytes.len(), "segment {index} overruns");
            let page = (vaddr - 0x10_0000) / (2 * PAGE_SIZE);
            let expected = (page as u8).wrapping_add(1);
            assert_eq!(
                bytes[offset], expected,
                "segment {index} data must sit at its p_offset"
            );
            loads += 1;
        }
        assert!(loads >= 20, "most of the 80 pages fit under 100 KiB");
        assert!(loads < 80, "the limit must truncate the dump");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_zero_limit_or_piped_pattern_writes_nothing() {
        let dir = temp_core_dir("suppressed");
        let pattern = format!("{}/core", dir.display());
        let auxv = [(0u64, 0u64)];
        let mut mem = rox_mem::VmSpace::new();
        mem.map_fixed(0x10_0000, PAGE_SIZE, Perms::RW).unwrap();
        let process = sample_process(pattern.as_bytes(), 0, &auxv);
        assert!(write_core(&mem, &process, 11, 0, 0).unwrap().is_none());
        let piped = sample_process(b"|/usr/bin/handler %p", 1 << 20, &auxv);
        assert!(write_core(&mem, &piped, 11, 0, 0).unwrap().is_none());
        assert!(!dir.join("core").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn args() -> CoreNameArgs<'static> {
        CoreNameArgs {
            pid: 4096,
            uid: 1000,
            gid: 1000,
            signo: 11,
            time_secs: 1_700_000_000,
            comm: b"crash\0\0\0\0\0\0\0\0\0\0\0",
            exe: Some(b"/tmp/dir/crash"),
            limit: 1 << 20,
        }
    }

    #[test]
    fn core_pattern_expands_every_specifier() {
        let name = expand_pattern(b"core.%p.%u.%g.%s.%t.%e.%E.%c.%%", &args()).unwrap();
        assert_eq!(
            String::from_utf8(name).unwrap(),
            "core.4096.1000.1000.11.1700000000.crash.!tmp!dir!crash.1048576.%"
        );
    }

    #[test]
    fn core_pattern_drops_pipes_empty_names_and_unknown_specifiers() {
        assert_eq!(expand_pattern(b"|/usr/bin/handler %p", &args()), None);
        assert_eq!(expand_pattern(b"", &args()), None);
        let name = expand_pattern(b"core.%q.%", &args()).unwrap();
        assert_eq!(name, b"core..");
    }

    #[test]
    fn core_pattern_suppresses_oversized_names() {
        let long = format!("core.{}", "x".repeat(200));
        assert_eq!(expand_pattern(long.as_bytes(), &args()), None);
    }

    fn vma(kind: VmaKind, perms: Perms, start: u64) -> Vma {
        Vma {
            start,
            end: start + PAGE_SIZE,
            perms,
            kind,
        }
    }

    #[test]
    fn the_default_filter_selects_anonymous_but_not_file_private_pages() {
        assert!(vma_selected(
            &vma(VmaKind::Heap, Perms::RW, 0x1000),
            DEFAULT_COREDUMP_FILTER
        ));
        assert!(!vma_selected(
            &vma(VmaKind::Image, Perms::RW, 0x1000),
            DEFAULT_COREDUMP_FILTER
        ));
        assert!(vma_selected(
            &vma(VmaKind::Image, Perms::RW, 0x1000),
            DEFAULT_COREDUMP_FILTER | (1 << 2)
        ));
        assert!(!vma_selected(
            &vma(VmaKind::Stack, Perms::READ, 0x1000),
            DEFAULT_COREDUMP_FILTER
        ));
    }

    #[test]
    fn auxv_helpers_terminate_the_vector() {
        let mut mem = rox_mem::VmSpace::new();
        mem.map_fixed(0x10_0000, PAGE_SIZE, Perms::RW).unwrap();
        mem.write_u64(0x10_0000, 6).unwrap();
        mem.write_u64(0x10_0008, 4096).unwrap();
        mem.write_u64(0x10_0010, 0).unwrap();
        mem.write_u64(0x10_0018, 0).unwrap();
        assert_eq!(
            read_auxv(&mem, 0x10_0000),
            vec![(6, 4096), (0, 0)],
            "the vector must stop at AT_NULL"
        );
        assert_eq!(auxv_bytes(&[(6, 4096)]).len(), 32);
    }

    #[test]
    fn sve_za_and_zt_notes_describe_the_live_register_sets() {
        let mut cpu = CpuState::new();
        cpu.set_vl_bits(512).unwrap();
        cpu.set_zr(
            0,
            rox_state::ZReg::from_words_full([0x0101_0101_0101_0101; 32]),
        );
        cpu.set_pr(0, 0x0000_00ff);
        cpu.set_ffr(0x0000_0001);
        let sve = sve_note(&cpu);
        let layout = SveLayout::new(64);
        assert_eq!(sve.len(), layout.total, "SVE regset size");
        assert_eq!(u32_at(&sve, 0) as usize, layout.total, "header size");
        assert_eq!(u16_at(&sve, 8), 64, "header vl");
        assert_eq!(u16_at(&sve, 10), 256, "header max_vl");
        assert_eq!(u16_at(&sve, 12), SVE_PT_REGS_SVE, "header flags");
        assert_eq!(&sve[layout.z..layout.z + 64], &[1u8; 64], "Z0 bytes");
        assert_eq!(sve[layout.p], 0xff, "P0 first byte");
        assert_eq!(sve[layout.p + 1], 0, "bits above VL are not emitted");
        assert_eq!(sve[layout.ffr], 1, "FFR first byte");

        cpu.write_svcr(u64::from(rox_state::SVCR_ZA), u64::from(rox_state::SVCR_ZA));
        cpu.zt0.set_byte(0, 0x5a);
        let za = za_note(&cpu);
        assert_eq!(za.len(), ZA_HEADER_SIZE + rox_state::ZA_BYTES);
        assert_eq!(u32_at(&za, 0) as usize, za.len(), "ZA header size");
        assert_eq!(u16_at(&za, 8), rox_state::SVL_BYTES as u16, "ZA vl");
        assert_eq!(za[ZA_HEADER_SIZE], 0, "ZA row 0 is zeroed");
        let zt = zt_note(&cpu);
        assert_eq!(zt.len(), 80, "user_zt_header plus ZT0");
        assert_eq!(u64_at(&zt, 0), 80, "ZT header size");
        assert_eq!(zt[ZT_HEADER_SIZE], 0x5a, "ZT0 byte");
    }
}
