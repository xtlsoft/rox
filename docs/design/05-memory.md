# 05 — Memory: address space, tagged pointers, ordering, atomics

Detail and rationale: [research memo](../research/design-memo.md) §4.

## 1. User-mode address space: identity, owned by rox

Guest VA == host VA, so guest addressing modes become host addressing modes, syscall pointers
pass straight through, and thunked libraries share pointers.

* rox is its own loader and its own `mmap` allocator. At startup it reserves the whole guest zone
  `[64 KiB, 2^45)` as `PROT_NONE|MAP_NORESERVE` and carves guest mappings out of it with
  `MAP_FIXED`. Host allocations (thunked GPU drivers, host malloc) can then never land in guest
  space, and guest `MAP_FIXED` can never hit rox.
* Zone layout:

  | Range | Use |
  |---|---|
  | `[64 KiB, 1 GiB)` | guest executables, DSOs and `PROT_EXEC` mappings (low-address immediates, 02 §2.4) |
  | `[1 GiB, 2 GiB)` | shadow dispatch map (01 §5.2), withheld from the guest |
  | `[2 GiB, 4 GiB)` | code cache, withheld from the guest |
  | `[4 GiB, 2^45)` | guest data, heap, mmap, stacks |
  | `≥ 2^45` | rox itself (static PIE, own allocator, tables, thread stacks) |

* 48-bit guest VA on a 47-bit host is not a problem: the familiar `0xaaaa…`/`0xffff…` addresses
  are kernel *choices*, and 39-bit arm64 kernels are common, so portable software assumes no more.
  Exceptions are sanitizer runtimes with fixed shadow layouts (TSan) and `MAP_FIXED` above 2^47.
* **All runtime and syscall code uses `GuestAddr`/`GuestPtr<T>`**, even though the conversion is
  the identity today. That keeps a **non-identity mode** possible: guest memory at
  `GS base + VA`, with generated code using a `gs:` override (1 prefix byte, no register; needs
  FSGSBASE). This covers high-VA binaries, a hardened mode, and full 48-bit guests on LA57 hosts.
* The code-low policy reduces code ASLR entropy to about 18 bits. This is documented, and
  `--aslr=full` disables the trick.
* Page size: `AT_PAGESZ=4096`. aarch64 ELFs are linked with 64 KiB max-page-size and load fine.
  The hard case for translators, where the host page is larger than the guest's, can't happen in
  this direction.

## 2. TBI and tagged pointers; MTE, PAC, BTI

* Linux enables TBI for every arm64 process, and **Android tags heap pointers (`0xB4…`, bit 63
  set)**, as does HWASan. On x86 such an address is non-canonical: `#GP`, SIGSEGV, no fault
  address.
* **Intel LAM and AMD UAI don't help.** LAM never masks bit 63, Linux supports only LAM_U57, and
  UAI isn't upstream. Neither is present on the dev machine.
* Strategy: **speculate untagged.** The `#GP` handler decodes the access from the recovery map,
  strips the tag, emulates the access and counts it. Past a threshold it retranslates the site,
  then the block, then switches the whole process to **tagged mode**. In tagged mode, a base
  register is untagged once per block with `pext rt, raddr, rmask` (a flag-free AND with a pinned
  `0x00FF…` mask), never for SP- or PC-relative accesses. That costs roughly 0.3–0.5 uops per
  access. Processes start in tagged mode when the guest is known to tag (bionic, HWASan note,
  `PR_SET_TAGGED_ADDR_CTRL`).
* The syscall layer untags pointers exactly as the arm64 tagged-address ABI does.
* **PAuth, BTI, GCS and MTE are not advertised by default.** The hint-space forms (`PACIASP`,
  `AUTIASP`, `BTI`) are architectural NOPs, so they cost nothing. `--pauth` for binaries that
  require v8.3 uses an IMPLEMENTATION DEFINED PAC (1–2 `aesenc` rounds), which the architecture
  permits. MTE, if ever needed, would use shadow tags and run 1.5–2× slower; it's a compatibility
  feature only.

## 3. Alignment and split locks

* Ordinary unaligned accesses are fine on both sides. Use only alignment-agnostic host forms on
  guest memory (`vmovdqu`, VEX memory operands). Never use `vmovdqa/vmovaps` or legacy-SSE memory
  operands.
* **Exclusives and LSE atomics must be naturally aligned on Arm (SIGBUS BUS_ADRALN).** A misaligned
  `lock` on x86 is a *split lock*: thousands of cycles, and current kernels throttle the thread
  (about 10 ms) or kill it (`split_lock_mitigate=1` on the dev box). Emit
  `test addr, size-1; jnz align_fault` before every locked operation whose alignment isn't proven.
* **Don't advertise FEAT_LSE2 (USCAT).** With it, every aligned X-register LDP/STP becomes 16-byte
  single-copy atomic and would have to go through vector moves. Without it, 128-bit atomics use
  CASP → `cmpxchg16b`. A strict switch exists.

## 4. Memory ordering (Arm weak → x86 TSO)

TSO is a legal refinement of the Arm model, so **plain accesses, LDAPR and all weaker-than-TSO
barriers need no code at all.** Only store→load ordering is missing.

| Guest | Host |
|---|---|
| `ldr/str/ldp/stp`, NEON/SVE loads and stores | plain moves |
| `dmb ishld`, `dmb ishst` (and osh/nsh) | nothing |
| `dmb ish/sy`, `dsb *` | `lock or dword [rsp-64], 0` (cheaper than `mfence`) |
| `isb` | nothing (ends the translation unit) |
| `ldapr/ldapur` | plain load |
| `ldar` | plain load + lazy-barrier check |
| `stlr/stlur` | P1: `xchg`. P3: lazy release barrier |
| LSE / exclusives, any A/L suffix | `lock`-prefixed op (a full barrier for free) |

**STLR is the trap.** RCsc requires that a STLR followed by an LDAR not be reordered. Mapping
every STLR to `xchg` is always correct, but it charges about 20 cycles to every release store
(unlocks, RCU publish), which native x86 does with a `mov`. The **lazy release barrier** fixes
this:

* STLR → `mov [m], r; mov byte [rbp+rel_pending], 1`.
* LDAR → `cmp byte [rbp+rel_pending], 0; jne drain`, then the load. `drain` runs the locked no-op
  and clears the flag. Locked instructions also clear it.

There are never more drains than STLRs, and unlock-heavy code without LDAR pays none. It's
validated with litmus tests before it becomes the default.

Implemented and on by default with parallel threads (`T1Config::lazy_release`,
`ROX_STLR=xchg` is the kill switch); the flag-free encodings, the static shortcuts, the
litmus results and the numbers are in PARALLEL-THREADS.md section 25.

## 5. LSE and exclusives

* **Advertise LSE and LRCPC.** Outline atomics in GCC/LLVM, Go and the kernel then pick single
  instructions:

  | LSE | x86 |
  |---|---|
  | `cas*` | `lock cmpxchg` (Xs↔RAX semantics match) |
  | `casp`, LSE128 | `lock cmpxchg16b` (+16-byte alignment check) |
  | `ldadd` | `lock xadd` |
  | `swp` | `xchg` |
  | `stclr/stset/steor` (Rt = ZR) | `lock and(not)/or/xor` |
  | `ldclr/ldset/ldeor` returning the old value, `ld[su]max/min` | `cmpxchg` loop |

* **LL/SC** (musl, old static binaries, hand-written asm):
  * T1/T2 **idiom fusion** turns canonical `ldxr; op; stxr; cbnz` loops into one locked
    instruction. This is exact whenever the loop body is a pure function of the loaded value.
  * Generic path: LDXR records (addr, size, value), and STXR does `lock cmpxchg` against the
    recorded value. The record is cleared on CLREX, signal delivery and syscalls. LDXP/STXP use
    `cmpxchg16b`.
  * **ABA honesty**: the generic path succeeds on A→B→A where hardware would fail. Compiler CAS
    loops can't tell the difference, but hand-written pointer-swinging LL/SC can.
    `ROX_STRICT_EXCLUSIVE=1` adds per-granule write generations, for debugging and conformance
    (PARALLEL-THREADS.md section 25).

## 6. System mode

See [08](08-system-mode.md): the softmmu TLB (S executor) and shadow paging in a VM (V executor).
