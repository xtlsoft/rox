# Functionality roadmap (2026-11-26)

Goal: rox runs real arm64 Linux software (distro userlands, language runtimes, servers, build
tools) as well as qemu-user does, and faster, with a CLI people can use daily. Performance work
continues in parallel, but missing functionality now has priority.

Rule for every item: **differential against qemu-aarch64** (output and exit code), a regression
test, the default engine (T2) and `--engine interp` both correct, and no slowdown on
`tools/bench/apps.sh`.

## Where we are

Already in: processes/threads (parallel by default, one host thread per guest thread; cooperative with `--threads=coop`), signals with full frames, ptrace, core dumps,
seccomp, io_uring, epoll/eventfd/timerfd/signalfd/inotify/pidfd/memfd, emulated /proc and /sys,
the AdvSIMD/SVE/SME ISA surface, a system-mode Linux boot, the new CLI, a syscall pass that fixed
DNS, sqlite file databases and about 60 ENOSYS calls.

The gaps that real programs hit:

| Gap | Who hits it |
|---|---|
| Guest threads run on **one host thread**; `nproc` = 1 | every multithreaded program: make -j, compilers, Go, Java, Node, servers, zstd -T0 |
| SysV IPC (shm/sem/msg), POSIX mqueue, keyctl, fanotify, newest syscalls (442+) | PostgreSQL, X11/SHM apps, systemd tools, glibc 2.40+ |
| No rootfs ("chroot") mode, no binfmt_misc, no PATH search | running a whole arm64 distro, docker `--platform linux/arm64`, scripts |
| setuid family no-ops, fake ps/df/Umask, procfs fidelity | sudo-less tools, ps/top, install scripts |
| Controlling-terminal job control only under the interpreter | interactive shells, vim/less/htop under the JIT |
| ISA features compilers emit for newer targets: CSSC, MOPS, LRCPC3, LSE2, non-hint PAuth, FJCVTZS, SHA512/SHA3/SM3/SM4, RNDR, FlagM | glibc 2.38+ memcpy (MOPS), JS engines (JSCVT), OpenSSL, armv8.3+/armv9 builds |
| No gdbstub, `--strace` forces the interpreter, no reproducible package | debugging guests, shipping |
| 13 known failing tests | trust in the test suite |

## Workstreams

Each one runs as its own agent in its own cobuild sub-view. Merges go through me: rebase, build,
test, clippy, e2e, apps A/B.

### WS-G: real-world compatibility matrix (drives the rest)
- `tools/compat/`: fetch arm64 rootfs images (docker `--platform linux/arm64` export, or the
  ubuntu-base / Alpine minirootfs tarballs with checksums) into `target/compat/`.
- Run a program list under qemu-aarch64 and rox (t2, interp) and compare stdout, stderr and the
  exit code, with a timeout:
  - shells and coreutils;
  - python3, including a venv and a pure-Python package;
  - perl;
  - git: init, commit and clone of a local repo;
  - gcc/g++: hello world plus a multi-file build with `make -j`;
  - node;
  - a Go static binary, plus `go build` itself;
  - openjdk: `java -version` and a small program;
  - rustc;
  - curl https, openssl speed, sqlite;
  - nginx plus curl;
  - redis-server plus redis-cli;
  - postgres initdb and a query;
  - `apt-get` / `apk` in the rootfs.
- Output goes to `docs/COMPAT.md`: a pass/fail table with the first divergence for each failure. Every
  failure becomes a routed item for one of the other workstreams.
- Done when: the harness runs in under 15 minutes and the table is published. The target for this
  round is that everything qemu passes, rox passes.

### WS-A: parallel guest threads (largest item)
- One host thread per guest thread under T1/T2, with the cooperative scheduler kept as
  `--threads=coop` and as the T0 path. **Default flipped** (PARALLEL-THREADS.md §22): parallel
  is the default under T1/T2; `--threads=coop` / `ROX_THREADS=coop` opts out.
- **Translated code:**
  - a shared code cache with safe publication: translate under a lock, read lock-free;
  - unlinking and invalidation through per-thread epochs or safe points;
  - SMC and munmap invalidation across threads.
- **Guest state and atomics:**
  - per-thread CpuState and dispatch state;
  - LDXR/STXR and LSE atomics on host atomics (system mode's threaded JIT already has a global
    exclusive monitor to reuse);
  - x86 TSO is stronger than arm64, so plain loads and stores need no fences.
- **Kernel interfaces:**
  - futex on host futexes directly;
  - blocking syscalls block the host thread;
  - signals go to the right host thread (tgkill), and translated code is interrupted at the next
    block boundary or chained-exit check;
  - mmap/mprotect/brk serialized;
  - fork from a threaded process, execve killing the other threads, robust lists, PI futexes.
- `nproc` and sched_getaffinity report the host CPUs.
- Done when:
  - a pthread stress suite (mutex/condvar/atomics/TLS/cancel/signals) matches qemu;
  - zstd -T4 and xz -T4 scale;
  - make -j inside the rootfs works;
  - the Go and Java runtimes start;
  - no single-thread slowdown.
- First step: a design doc (with a Fable review) before code.

### WS-B: syscall completeness
- A **coverage audit**: the full aarch64 syscall table (0..467), classified as implemented,
  passthrough, stub or ENOSYS. A test pins the table, and `docs/SYSCALLS.md` is generated from it.
- SysV IPC:
  - msg and sem pass through to the host;
  - shmget/shmat/shmdt/shmctl attach host shm into guest memory (needed by PostgreSQL and X11
    MIT-SHM).
- POSIX mqueue (180–185), keyctl/add_key/request_key, fanotify, name_to_handle_at /
  open_by_handle_at, adjtimex/clock_adjtime (read paths), sched_setattr/getattr, io_pgetevents.
- 442+:
  - mount_setattr and the other new mount API calls (where unprivileged);
  - cachestat, fchmodat2;
  - futex_wake/futex_wait/futex_requeue (454–456);
  - statmount/listmount, the lsm_* calls, setxattrat and friends, open_tree_attr.
- Real credentials: the setuid/setgid/setres*/setgroups/capset family passes through to the host,
  so failures report EPERM as the kernel would; umask is real.
- Done when:
  - no ENOSYS for any syscall glibc 2.41 or musl 1.2.5 calls, except ones that are genuinely
    privileged;
  - LTP subset extended to the new calls.

### WS-C: rootfs mode, binfmt, launching
- `rox --rootfs DIR prog`: proot-like path translation for a whole arm64 distro:
  - `/` is DIR; `/proc`, `/sys`, `/dev`, `/tmp` and `$HOME` are bound from the host (configurable
    `--bind host:guest`);
  - `/proc/self/exe`, cwd, symlinks, `..` escapes and openat2 RESOLVE_* handled;
  - execve of arm64 ELFs stays in rox, and x86 ELFs run on the host.
- `rox shell DIR`: a convenience wrapper that starts the rootfs's login shell. Example target:
  `rox --rootfs ubuntu-24.04-arm64 /bin/bash` then `apt-get install` works.
- Make `-L/--sysroot` (qemu `-L` semantics: sysroot first, then host) consistent for every path
  syscall, and auto-detect the usual sysroots (`/usr/aarch64-linux-gnu`, `/usr/gnemul/qemu-aarch64`,
  qemu-binfmt paths).
- `rox binfmt install|uninstall|status`: registers the aarch64 ELF magic with the `F` (fix binary)
  flag, or prints the exact command when not root. Then `./arm64-prog` and docker arm64 images run
  through rox.
- PATH search for bare program names; `#!` scripts as the top-level program.
- Done when:
  - an Ubuntu 24.04 arm64 rootfs boots to an interactive bash under rox;
  - apt-get update and install of a small package succeed;
  - a binfmt round trip works in a test container.

### WS-D: ISA features for current toolchains
- An **audit** of the decoder against what GCC 14 / LLVM 19 emit for `-march=armv8.2-a`
  through `armv9.4-a` and for Neoverse N1/N2/V2 tuning. Disassemble the rootfs binaries from WS-G
  and count undecoded words.
- Implement (T0 first, then T1 native templates for the hot ones):
  - FEAT_CSSC (ABS/CNT/CTZ/SMAX/UMIN…);
  - FEAT_MOPS (CPYx/SETx, which glibc's memcpy and memset IFUNCs select);
  - FEAT_LRCPC/LRCPC2/LRCPC3 and FEAT_LSE2;
  - non-hint PAuth (RETAA/BRAA/LDRAA…, with PAC as an identity transform plus correct auth
    semantics) and BTI landing pads;
  - FEAT_JSCVT (FJCVTZS, used by V8/JSC);
  - FEAT_SHA512/SHA3/SM3/SM4, implemented and advertised so OpenSSL selects them;
  - FEAT_RNG (RNDR/RNDRRS), FEAT_FlagM/FlagM2, FEAT_FHM, FEAT_DPB/DPB2, FEAT_HBC, FEAT_WFxT;
  - the unimplemented MRS registers behind today's persona test failures.
- Add a `neoverse-n2` style persona whose HWCAPs match real hardware, and consider making it the
  default once the matrix is green on it.
- Done when:
  - zero undecoded instructions across the WS-G rootfs binaries;
  - OpenSSL and glibc select the new kernels and match qemu `-cpu max`.

### WS-E: tooling and shipping
- **gdbstub:** `rox -g PORT prog` for gdb-multiarch, with registers including V/SVE, memory,
  software and hardware breakpoints, watchpoints, single-step, threads, and stopping on signals.
  It works under T1/T2; a breakpoint invalidates the block containing it.
- `--strace` on every engine (the syscall layer is shared) with qemu-like formatting, plus
  `--strace-file`.
- `--stats` as a readable summary.
- `cargo xtask dist`: builds a reproducible tarball (bin/rox, man page, completions, README,
  optional .deb) to replace the hand-made package. The build id is embedded in `--version`.
- `rox doctor`: checks the sysroot, binfmt, host CPU features and the code cache directory.
- Done when: gdb can set a breakpoint in a T2-hot loop, inspect registers and continue; the dist
  tarball installs and runs on a clean machine.

### WS-F: terminals and job control under the JIT
- Controlling-terminal job control (TIOCSCTTY, foreground process groups, SIGTTIN/SIGTTOU,
  TOSTOP) in the T1/T2 dispatchers, not just T0. Covers SIGWINCH and resizing.
- A pty test harness that drives bash, vim, less and htop.
- Done when: an interactive bash under rox (default engine) supports Ctrl-Z, `fg`, `bg`, and
  vim/less work in a pty test.

### WS-H: test-suite hygiene (small)
- Fix or quarantine with a reason all 13 known failures:
  - rox-cli: job_control 1, persona 2, sve2p2_fp8 1, threads futex 1;
  - rox-linux-user: 8, several of which are cross-compile errors (`syscall()` and `getrandom`
    undeclared, splice).
- Fix the flaky epoll ET test.
- Done when: `cargo test --workspace` is green.

## Order and parallelism

| Wave | Runs | Why |
|---|---|---|
| 1 (now) | WS-G, WS-B, WS-C, WS-D, WS-E, WS-H; WS-A design doc | independent areas: harness, syscalls, paths/launch, decoder, tooling, tests |
| 2 | WS-A implementation, WS-F; the fixes WS-G routes back | WS-A touches the dispatcher, futex and signals, so it starts once WS-B and WS-H have landed |
| 3 | default persona decision, matrix to 100% of qemu, docs/STATUS refresh | needs the matrix numbers |

Conflict boundaries:
- WS-B puts new syscalls in new modules (`syscall/ipc.rs`, `syscall/newer.rs`) and keeps
  `syscall.rs` edits to dispatch lines.
- WS-C owns path resolution and the CLI launch path.
- WS-D owns `rox-a64`, `rox-interp` and the T1 templates for the new instructions.
- WS-E owns the new gdbstub crate, xtask dist and strace formatting.
- WS-A owns the threading, the dispatcher and the code-cache concurrency.

Model use: Opus for WS-A, WS-C and WS-D; Sonnet for the WS-B passthrough bulk, WS-G harness scripting
and WS-H; a Fable review for the WS-A design.

## Progress (2026-11-26, main v22543)

Compat matrix (docs/COMPAT.md, 48 real programs vs qemu-aarch64):

| | morning | now |
|---|---|---|
| rox t2 (default) | 18/48 | 47/48 under 5-way parallel load; py-multiprocessing passes alone (3/3) |
| rox interp | 21/48 | 31/48 (the rest are mostly timeouts) |

Done:
- WS-B: syscall table, SysV/POSIX IPC, real credentials.
- WS-C: `--rootfs`, `rox shell`, binfmt, PATH.
- WS-D and isa2: CSSC, MOPS, RCPC3, PAuth, crypto, SVE decode at 97.5% of objdump's coverage.
- WS-E: gdbstub, strace, stats, dist, doctor.
- WS-F: job control under the JIT.
- WS-H and hygiene: green tests, flake fixes, `/proc/self/fd` host safety, startup 4.6 → 3.0 ms.
- Code-cache flush, the 47-bit address space (Go, Java, rustc), and process, fd and signal semantics.
- JIT miscompiles: EON-zr, shifted-MVN flags, LDPSW, flag liveness.
- WS-A: M1 (native atomics), M3 (shared translator plus per-thread runners), M4a (stop-the-world core).

Open:
- WS-A M4b–M8, about 13.5 agent-days. This is what makes javac and other thread-heavy programs fast; javac is currently 208 s vs 5 s under qemu.
- Poll cost is still 6–8% on `sh`.
- The node worker stall under t1: a guest spin, because YIELD is a NOP.
- Interp per-process credentials.
- Native T2 lowering of MOPS and the SVE string routines, needed before the default persona can move to neoverse-n2.
- LICENSE file.
