# 07 — Linux user mode

Detail and rationale: [research memo](../research/design-memo.md) §9.

## 1. Shape of the layer

* Both sides are LP64 little-endian with mostly the same asm-generic UAPI, and guest VA == host
  VA. **The default action for a syscall is to renumber it and pass it through.** The work is an
  explicit deny-list of differences (§2), found mechanically rather than by reading headers.
* Fast path: `SVC` → inline register shuffle (x8→rax; x0–x5 → rdi, rsi, rdx, r10, r8, r9) → host
  `syscall` inside a **safe-syscall stub**. This is QEMU's technique: check the pending-signal flag
  just before `syscall`, and have the handler rewind the PC if it interrupted the stub before that
  instruction, which closes the lost-wakeup race. `-errno` values are identical on both sides.
* **Freestanding runtime by default**: `no_std`, raw syscalls, its own allocator, no host libc in
  the process. Guest threads are raw `clone`s, so tids, `CLONE_CHILD_CLEARTID`, robust lists and PI
  futexes are the kernel's own. When host-library thunking is enabled, the process instead hosts
  glibc and uses pthreads. This is decided at process start, and the two models are never mixed.

## 2. Deny-list (by how often it bites)

| Area | Difference |
|---|---|
| syscall numbers | arm64 has only the generic table: no `open/stat/fork/pipe/dup2/poll/select/epoll_wait…` |
| **open flags** | `O_DIRECTORY/O_NOFOLLOW/O_DIRECT/O_LARGEFILE` **have different values** (arm64 040000/0100000/0200000/0400000 vs x86 0200000/0400000/040000/0100000). Translate in `open*`, `openat2`, `fcntl(F_GETFL/F_SETFL)`, and anywhere flags are echoed back |
| `struct stat` | different layout (128 vs 144 bytes). `newfstatat` is implemented via `statx`, which is identical |
| **`epoll_event`** | packed (12 bytes) on x86-64, 16 bytes on arm64: convert arrays in `epoll_ctl/epoll_pwait/epoll_pwait2` |
| `clone` | argument order: arm64 `(flags, stack, ptid, tls, ctid)`, x86-64 `(flags, stack, ptid, ctid, tls)`. `clone3` is common |
| signals | arm64 frames, `ucontext`, `sigcontext` record chain, MINSIGSTKSZ (5120+ vs 2048), vDSO sigreturn trampoline |
| mmap/mprotect | `PROT_BTI`/`PROT_MTE` (arm only), `MAP_32BIT` (x86 only); address policy belongs to rox (05) |
| prctl | `PR_SVE_*`, `PR_SME_*`, `PR_PAC_*`, `PR_SET_TAGGED_ADDR_CTRL`, `PR_MTE_*` emulated; x86 `arch_prctl` is never exposed |
| **seccomp** | guest filters test `AUDIT_ARCH_AARCH64` and arm64 numbers, so they can't be installed in the host kernel. rox interprets the cBPF at syscall entry (functional, not a security boundary). Browsers and container runtimes need this |
| **io_uring** | submissions bypass the syscall layer: O_* flags in OPENAT SQEs and `epoll_event` in EPOLL_CTL SQEs are wrong as written. Rewrite SQEs at `io_uring_enter`, refuse SQPOLL, and hide unsupported opcodes from the probe |
| identity | `uname.machine = aarch64`, `AT_PLATFORM`, `/proc/cpuinfo`, `/proc/self/{exe,maps,auxv,cmdline,stat}`, `/sys/devices/system/cpu/**` |
| **rseq** | **ENOSYS.** The kernel aborts critical sections by rewriting the *host* PC, which can't be mapped to guest critical sections. glibc and tcmalloc fall back cleanly. A fast `getcpu` is provided instead |
| ptrace | a built-in gdbstub first. Guest-visible ptrace (strace/gdb running as guests) is late work |
| perf/bpf/userfaultfd/kcmp | pass through where layout-compatible, else ENOSYS |
| core dumps | rox writes aarch64 ELF cores on fatal signals |

`ioctl` passes through by default (DRM, V4L2, ALSA, tty and sockets have the same LP64 layouts),
with a small exception table. Exceptions are found by an **ABI layout differ**: `sizeof`/`offsetof`
probes generated from kernel UAPI headers, compiled with both the cross and the host compiler,
then diffed. The same tool covers syscall structs.

## 3. Process environment

* **Loading**: rox is the ELF loader for static, static-PIE and dynamic binaries. The aarch64
  `PT_INTERP` comes from a guest sysroot (`--sysroot`, or a Debian arm64 rootfs fetched by
  `cargo xtask rootfs`), with overlay path translation.
* **exec**: `binfmt_misc` registration with flags `F P C O`, plus an internal re-exec fallback.
  When a guest execs an x86-64 binary, it **runs natively**. Setuid guests can't be honoured.
* `/proc/self/maps` is synthesised from rox's VMA table, hiding rox and showing `[heap]`,
  `[stack]` and `[vdso]`. glibc, GCs, sanitizers and unwinders parse it.
* **auxv**: `AT_HWCAP/HWCAP2/HWCAP3` from the persona (06 §2), consistent with emulated EL0
  ID-register `MRS`. Also `AT_PAGESZ=4096`, the correct `AT_MINSIGSTKSZ`, `AT_RANDOM` and
  `AT_SYSINFO_EHDR`.
* **vDSO**: a tiny synthetic aarch64 image. `__kernel_rt_sigreturn` uses the exact
  `mov x8,#139; svc #0` bytes, because unwinders pattern-match them.
  `__kernel_clock_gettime/gettimeofday/clock_getres` use a reserved trap encoding that the
  translator turns into a **direct call into the host vDSO** (about 25 ns instead of a syscall).
* **Signals**: one host handler. Synchronous faults are converted through recovery maps;
  asynchronous signals are queued and delivered at safepoints (01 §6). Host handlers are installed
  without SA_RESTART, and guest SA_RESTART is done by rewinding the guest PC to the SVC. Frames are
  exact: `siginfo`, `ucontext`, and the `__reserved` record chain (`fpsimd_context`,
  `esr_context` with a synthesised ESR whose WnR bit comes from the host page-fault error code,
  `sve_context`, `za_context`, `extra_context`). Runtimes read *and modify* these before
  `rt_sigreturn`. One RT signal is reserved for kicks and hidden from the guest.
* **fork/vfork**: host `fork` (the code cache is COW-shared for free). vfork is emulated as fork.
  Host VMA count and populated page tables are kept small because fork cost scales with them.
  Spawn-heavy workloads (configure, make) are benchmarks.
* **futex** and robust lists pass through.

## 4. Host library thunking (`rox-thunks`)

Because 64-bit layouts mostly match, thunking is an **optimisation**, not a compatibility
requirement. Targets are ranked by time spent × call granularity:

* **Level 0, inside the translator**: mem*/str* through MOPS, plus entry-point replacement of NEON
  routines keyed by DSO build-id + symbol, and zlib `crc32`. No ABI surface, large payoff, early.
* **Level 1, pure-compute C APIs**: zlib/zstd/lz4/brotli, BLAS/LAPACK/FFTW, libjpeg/png. libm is
  opt-in only, since results aren't bit-identical to the aarch64 libm.
* **Level 2, GPU and window system**: Vulkan (at the loader/ICD boundary), GL/EGL, possibly
  ALSA/PipeWire. Needs callbacks and wrapping of returned function pointers.
* **Never**: libc, libpthread, libstdc++. `FILE`, `pthread_mutex_t` (48 bytes on aarch64, 40 on
  x86-64), locale, TLS and unwinder state are not shareable.

Mechanism (FEX-style): a guest stub DSO with the real SONAME, whose functions are a reserved trap
encoding plus a thunk id. Host-side marshalling is generated from headers via libclang plus
annotations. AAPCS64 ↔ SysV differences:

| Topic | AAPCS64 | SysV x86-64 |
|---|---|---|
| integer args | x0–x7 | rdi, rsi, rdx, rcx, r8, r9 (args 7–8 spill) |
| FP/vector args | v0–v7 | xmm0–7 |
| structs > 16 B by value | pointer to the caller's copy | copied onto the stack |
| small structs | x regs; HFA/HVA in v regs | per-eightbyte classes |
| large struct return | buffer in **x8** | hidden first arg in rdi |
| variadic / `va_list` | regs then stack / 5-field struct | + `al` = vector count / array of a 4-field struct |
| `long double` | binary128 | x87 80-bit: **don't thunk** |
| `char` | unsigned | signed |

Around each host call: spill guest registers held in SysV caller-saved host registers, switch
MXCSR to the host default, save upper vector state if SVE is live, and run `vzeroupper`.
Callbacks get JIT-generated host-callable trampolines per (pointer, signature), which also work on
host-created threads by attaching a `CpuState` on demand. No longjmp or C++ exceptions cross the
boundary. Thunks are always **opt-in per library**.

### 4.1 Level 0 as built: native libc string routines

`crates/rox-thunks` implements the first part of level 0 inside the translator, for libc itself
(the "never" above is about sharing *state* with a host libc; these routines have none):

* **Recognition by code, not by symbol.** A table holds each supported implementation's length,
  first two words and an FNV-1a hash of all its words (direct branches out of the routine are
  hashed without their offset, and their targets must themselves be the routine the signature
  names, e.g. musl's `memmove` tail-calls `memcpy`). Stripped and static binaries are found the
  same way as `ld-musl`. Covered: Alpine musl 1.2.5 `memcpy`, `memmove`, `memset`, `memcmp`,
  `strlen`, `memchr`, `strcmp`; glibc 2.43's AArch64 `memcpy_generic`, `memset_generic`/`zva64`,
  `memcmp`, `strlen_asimd`/`generic`, `strchr`, `strchrnul`, `memchr_generic` (what IFUNC picks for
  rox's default persona). `tools/thunks/siggen.py` prints the signature of a new one.
* **The block at the entry** is the routine's first instruction with an inline host template in
  front of it. The template reads x0..x2, writes the routine's exact x0 (including each libc's
  conventions: musl's `memcmp` returns the byte difference, glibc's the sign except for its
  1- and 3-byte paths), and leaves like `RET x30`. A declining template (overlapping `memcpy`,
  more than 16 MiB) falls into the translated guest code. The block's guest range is the whole
  routine, so a write and `IC IVAU` anywhere in it drops the block, and a persistent cache
  replays it only over identical words. Regions and inlined calls never absorb such an entry.
* **Faults are the guest's.** Every guest access of a template is a fault site whose recovery
  leaves at the entry with nothing changed; the dispatcher runs the first instruction in T0 and
  the guest code from there, which raises the precise fault (or none, when the host only read
  ahead). Templates that write load-probe every source page and, for a multi-page destination,
  `lock or byte [page], 0` every destination page before the first store.
* **Not covered:** glibc's `strcmp` (its result is the difference of 64-bit windows shifted to
  the first differing bit, which depends on its load alignment), glibc's `memmove` (it branches
  into `memcpy`'s body), SVE and MOPS variants (the MOPS ones already run through the
  translator's MOPS fast path), musl's `strchr`/`strchrnul` (they spill a frame to the stack).
* `ROX_THUNKS=0` turns it off; `--stats` reports the blocks that use it.

## 5. Non-Linux hosts

User mode needs the Linux kernel ABI. On Windows and macOS, rox runs aarch64 Linux binaries by
booting a minimal aarch64 Linux in system mode, WSL2/Lima-style, with virtio-fs file sharing.
