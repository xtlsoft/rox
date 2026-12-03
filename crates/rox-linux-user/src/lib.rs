//! Linux user mode: ELF loader, address space, syscall translation, initial stack and the
//! static-binary run loop. See docs/design/07.
//!
//! Static, static-PIE and dynamic AArch64 ELF images are supported. A dynamic image with
//! `PT_INTERP` starts its interpreter (`ld-linux-aarch64.so.1`) from a guest sysroot; a dynamic
//! image without one, or with [`dynlink::LoadMode::Eager`], is loaded by the built-in eager
//! loader, which maps `DT_NEEDED` libraries, resolves symbols, applies `DT_RELA`/`DT_RELR`
//! relocations and sets up static TLS. See [`dynlink`] for the details and the limits.
//!
//! Public integration surface:
//!
//! - [`run_static`] loads and runs a path with inherited stdio.
//! - [`load_elf`] parses an in-memory image, maps it and builds the initial stack.
//! - [`load_elf_config`] takes a [`LoadConfig`] (sysroot, main path, dynamic mode).
//! - `VmSpace` (re-exported from rox-mem) is the page-granular address space.
//! - [`Syscalls`] is the generic arm64 syscall dispatcher.
//!
//! # What works
//!
//! * Static `ET_EXEC` and static-PIE `ET_DYN` images, including `R_AARCH64_RELATIVE`,
//!   `GLOB_DAT`, `JUMP_SLOT`, `ABS64`/`ABS32`, `DT_RELR`, the TLS relocation family and
//!   `PT_TLS` (static TLS block, TCB/DTV, `TPIDR_EL0`).
//! * Dynamic images started through `PT_INTERP`: the interpreter is loaded from the guest
//!   sysroot and receives the same `AT_PHDR`/`AT_ENTRY`/`AT_BASE` a Linux kernel would pass, so
//!   glibc's own loader performs library loading, symbol resolution, relocations and TLS.
//! * Dynamic images without an interpreter (hand-built `_start` + `.so`): the built-in eager
//!   loader maps `DT_NEEDED` libraries (`$ORIGIN` run paths included), builds a breadth-first
//!   global symbol scope, resolves through `DT_GNU_HASH` or `DT_HASH`, applies relocations
//!   eagerly and lays out the static TLS blocks of every module.
//! * Sysroot path overlay: with a sysroot configured, absolute guest paths resolve inside the
//!   sysroot when the file exists there. Absolute library paths and `/etc/ld.so.cache` never
//!   fall back to the host, so x86-64 host libraries cannot be mistaken for AArch64 ones.
//!
//! # Limits
//!
//! * No symbol versioning, no lazy binding (every `JUMP_SLOT` is resolved eagerly), no `DT_REL`.
//! * `R_AARCH64_IRELATIVE` cannot be called by the loader: a single-object static PIE carrying
//!   IFUNC relocations is assumed to self-relocate (glibc's `_dl_relocate_static_pie` does); in
//!   eager mode IRELATIVE is rejected with a clear error. `DT_INIT`/`DT_INIT_ARRAY` are not run
//!   by the eager loader.
//! * `fork` is copy-on-write (see [`cow::CowSpace`]): resident pages become shared
//!   reference-counted pages and either side copies a page only when it writes. The
//!   [`load_elf`] API still returns a [`VmSpace`], whose fork fallback is a deep copy; the
//!   `run_static*` entry points load T0 images into a `CowSpace`. There is no pid namespace
//!   and no full VFS: execve resolves a sysroot path's absolute symlinks inside the sysroot, but
//!   ordinary path lookups still follow host symlinks. symlinkat creates a real host symlink (the
//!   crate keeps no separate inode table), which readlinkat, stat/lstat and openat then see as
//!   the `S_IFLNK` inode the guest created. File-backed `mmap` is a snapshot:
//!   `msync` writes a MAP_SHARED mapping back and `MS_INVALIDATE` re-reads it, but there is no
//!   shared page cache with read(2)/write(2) or a second mmap. `/proc` and `/sys` are the small
//!   emulated subsets described below (there is no vDSO).
//! * `execve` follows `#!` scripts: it parses the interpreter and one optional argument, execs
//!   the interpreter with the script path and the original arguments, and allows four levels of
//!   interpreter nesting before reporting `ELOOP`. `execveat` accepts only `AT_FDCWD`.
//! * `AT_HWCAP`/`AT_HWCAP2` are reduced to what T0 can execute; Advanced SIMD, MOPS, LRCPC and
//!   FlagM are withheld until the translator covers the forms glibc dispatches to.
//!

//! # Events, timers, signals and procfs
//!
//! The event family is backed by the host wherever the object is real kernel state, so wakeups,
//! counter arithmetic and event queues are the kernel's own: eventfd(counter, semaphore and
//! nonblocking modes), timerfd(one-shot and interval, read returning the expiration count),
//! memfd(sealing through F_ADD_SEALS/F_GET_SEALS) and inotify(inotify_init1, inotify_add_watch,
//! inotify_rm_watch). An inotify watch names the same host file the guest would open, because the
//! guest's own file operations are the host operations the emulator performs; the event masks,
//! length-prefixed inotify_event records and IN_ONESHOT/IN_MASK_ADD rules are therefore the
//! kernel's and match qemu-user, which passes the same three calls straight through.
//!
//! epoll is an emulated instance: it keeps an ordered registration list of guest descriptors and
//! asks every registered source for its ready events on each wait, so a single wait can mix pipes,
//! eventfds, timerfds, inotify instances, signalfds and nested epoll instances.
//! EPOLLIN/OUT/PRI/RDNORM/WRNORM/RDHUP are reported as the source reports them, and EPOLLERR/
//! EPOLLHUP are reported even when not requested. EPOLLET reports a transition: a registration
//! remembers the ready bits it has already delivered and stays quiet until a new bit appears or
//! the source drains and becomes ready again. EPOLLONESHOT disables the registration after one
//! delivery and EPOLL_CTL_MOD re-arms it, reporting again immediately when the source is still
//! ready. EPOLLEXCLUSIVE is validated like the kernel (ADD only, never with ET/ONESHOT). A timed
//! wait that would block the only runnable guest blocks host-side on the underlying descriptors
//! and honours a deliverable signal with EINTR; with more than one guest runnable it yields first,
//! exactly like the host read and write paths.
//!
//! Sockets are host sockets behind guest descriptors, so queueing, protocol behaviour, shutdown,
//! SO_ERROR, SO_REUSEADDR, SO_RCVBUF/SNDBUF, TCP_NODELAY, getsockname/getpeername and epoll/poll
//! readiness are the kernel's. sendmsg/recvmsg gather and scatter the guest iovecs and translate
//! ancillary data: SCM_RIGHTS descriptor numbers are mapped in both directions (received
//! descriptors honour MSG_CMSG_CLOEXEC and are closed when the control buffer truncates them),
//! while SCM_CREDENTIALS, SO_PASSCRED and SO_PEERCRED carry the emulated process identity because
//! the host can only report the emulator's own pid. Emulated descriptors (epoll, signalfd, pidfd
//! and procfs) have no host object to pass, so they travel as tokens in the run's shared socket
//! table and arrive as a fresh guest descriptor with the receiver's own FD_CLOEXEC and close
//! semantics. MSG_PEEK, MSG_WAITALL, MSG_DONTWAIT and MSG_TRUNC keep their kernel meaning across
//! the cooperative paths, and SO_RCVTIMEO/SO_SNDTIMEO are emulated when a cooperative attempt has
//! made the host descriptor non-blocking. AF_UNIX pathname addresses go through the sysroot in
//! both directions and abstract names pass through unchanged. /proc/net/tcp, udp and unix are
//! generated from the guest's own socket set (one line per socket inode, the same inode fstat
//! reports) instead of leaking the host's network namespace.
//!
//! pidfd_open, pidfd_send_signal and pidfd_getfd are contained to the calling process, the only
//! process with a host identity in this model. A pidfd is a virtual handle rather than a host
//! pidfd so that signalling routes into the emulated queue (a host pidfd would fire a real signal
//! at the emulator); it is never readable because a process cannot observe its own exit, and
//! pidfd_getfd duplicates the caller's descriptor with FD_CLOEXEC, preserving the open file
//! description. Any other pid reports ESRCH.
//!
//! signalfd is emulated over the guest's pending signal set: a read returns the 128-byte
//! signalfd_siginfo for the lowest pending signal the descriptor watches and consumes it, a short
//! read is EINVAL, and epoll/poll readiness follows the pending mask. ppoll and pselect6 translate
//! their descriptor sets and deadlines to a host poll, honour the optional temporary signal mask,
//! and report EINTR when a signal becomes deliverable during the wait. dup3, pipe2 flags
//! (O_CLOEXEC/O_NONBLOCK/O_DIRECT), ftruncate, fallocate, copy_file_range, sendfile,
//! splice/tee/vmsplice, fadvise64, readahead, linkat, pread64/pwrite64 and statx are host
//! operations; getrandom, sched_getaffinity/sched_setaffinity, getcpu and prlimit64 are
//! modelled. splice and tee hand the pipe descriptors to the host so the kernel's own
//! direction, offset and SPLICE_F_* rules apply, and a cooperative call parks on the pipe that
//! ran dry or filled up. vmsplice copies the guest iovecs into a host buffer, because guest
//! pages are sparse and not host-addressable, and keeps the kernel's short-write, SIGPIPE and
//! EAGAIN behaviour.
//!
//! rseq is emulated per thread: registration accepts a 32-byte aligned area of at least
//! `sizeof(struct rseq)`, initialises `cpu_id_start`, `cpu_id`, `node_id` and `mm_cid` for the
//! single emulated CPU, reports EBUSY/EINVAL/EPERM exactly like the kernel on re-registration,
//! supports RSEQ_FLAG_UNREGISTER with the kernel's matching rules, and is inherited across
//! fork while a new thread starts unregistered. membarrier reports the command set it
//! implements from QUERY, returns CPU 0 from GET_CPU_ID, and tracks the expedited-private
//! registrations so an unregistered barrier is EPERM. kcmp compares the caller with itself or
//! its threads (other pids are ESRCH, as pidfd is contained): VM/FILES/FS/SIGHAND/IO/SYSVSEM
//! compare equal, KCMP_FILE distinguishes and matches open file descriptions including dups,
//! and KCMP_EPOLL_TFD resolves the epoll slot's target file. process_vm_readv/writev copy
//! between the caller and its own address space page by page, returning a partial count when a
//! fault follows some copied bytes, and validate flags, vector counts and the remote-empty
//! case in the kernel's order. getaffinity requires a whole cpumask word and writes exactly
//! 8 bytes; setaffinity accepts a 1..8-byte prefix and ignores the tail, matching the kernel's
//! clamping to cpu_possible_mask.
//!
//! /proc is a small emulated procfs generated from the guest process state and the guest VMA list,
//! never from the host's /proc: /proc, /proc/self and every tracked numeric /proc/<pid> are
//! directories read with getdents64, and maps, stat, status, statm, cmdline and comm are regular
//! read-only files; exe, cwd and root are resolved by readlinkat. The runner snapshots its
//! process table before a syscall that may inspect /proc, so a guest sees its own process, its
//! children, zombies waiting to be reaped, and the synthetic init at /proc/1, with no host pid,
//! name, descriptor or map leaking in. /proc/<pid>/task lists the group's thread ids and
//! /proc/<pid>/task/<tid> exposes the same files for one thread. /proc/<pid>/stat carries the
//! full 52-field kernel layout, including the signal masks, start/end code and data, stack start,
//! break, and the initial argv/envp string bounds, so tools that parse it see a complete record.
//! /proc/<pid>/fd and /proc/<pid>/fdinfo are directories over the target's descriptor table:
//! /proc/<pid>/fd/<n> is a symlink to the object's host path (or the kernel's anon_inode name
//! for a signalfd, epoll or pidfd), reopening it opens the host object, and
//! /proc/<pid>/fdinfo/<n> reports pos, flags and the host inode and mount id of a host-backed
//! descriptor. stat/statx on those paths report the synthetic object, and openat through a procfs
//! directory descriptor resolves relative names, so opendir/readdir/openat and readlinkat on a
//! directory descriptor all work. /proc/self/mountinfo and /proc/self/mounts (and the
//! /proc/mounts alias) describe the guest's own mount namespace: the sysroot as `/`, the
//! emulated procfs and sysfs, and the host device tree at /dev, with the kernel's source names
//! and no host path. A /proc path this emulator does not implement, including an untracked
//! numeric directory, reports ENOENT instead of leaking the host's file. /proc/cpuinfo reports
//! the one emulated CPU from the persona's HWCAP bits, with the kernel's Features/MIDR fields.
//!
//! /sys is a small emulated sysfs (see the sysfs module): the CPU tree
//! (/sys/devices/system/cpu with its online/possible/present/offline lists, the cpu0 topology
//! attributes and the regs/identification/midr_el1 register), and the device classes
//! /sys/class/net, /sys/class/block, /sys/class/misc and /sys/block backed by the guest device
//! table, with each device also reachable under /sys/devices/virtual. A user-mode guest starts
//! with loopback only; a runner that attaches virtio devices records them in
//! [`sysfs::GuestDevices`] (through [`RunOptions::devices`]) and the class entries follow. Any
//! other /sys path reports ENOENT rather than the host's own tree.
//!
//! statfs and fstatfs answer from the same mount table: /proc, /sys, /dev, /dev/pts, /dev/shm and
//! the sysroot report their own f_type magic and superblock flags, so `df`, `stat -f` and
//! `findmnt` see the guest's filesystems rather than the emulator's. Host-backed paths outside
//! those mounts keep the host's statfs, exactly as open and stat use the host file.
//!
//! Known limits of this family: epoll registrations are keyed by guest descriptor number rather
//! than by open file description, and an EPOLLET registration of a nested epoll instance follows
//! the inner instance's aggregate readiness rather than the kernel's nested ready-list edges; a
//! guest child has no host identity, so pidfd_open only names the caller; inotify watches a host path, so watching an emulated /proc file is not meaningful; a
//! blocking read of a signalfd with no pending signal and no other runnable guest reports EAGAIN
//! instead of deadlocking, because guest signals are only generated by guests; userfaultfd is
//! absent. Legacy POSIX AIO is an emulated context (see the aio module): io_setup/io_destroy/
//! io_submit/io_getevents/io_cancel run pread, pwrite, fsync and fdatasync synchronously at
//! submission, queue completions in submission order, signal the IOCB_FLAG_RESFD eventfd at
//! every completion and honour io_getevents' min_nr cooperatively on the guest clock; io_cancel
//! reports EINVAL because no request is ever outstanding. io_uring is a small emulated ring (see
//! the io_uring module): setup
//! publishes the kernel's own SQ/CQ/SQE geometry, enter consumes SQEs and posts CQEs, register
//! installs the fixed-file table, and NOP, READ, WRITE, READV, WRITEV, FSYNC and one-shot
//! POLL_ADD run on host and emulated guest descriptors. An operation that would block becomes
//! pending and parks the calling thread on its descriptor until another guest makes progress,
//! while RWF_NOWAIT completes with -EAGAIN; SQPOLL, IOPOLL and linked/drained submissions are
//! refused. nanosleep, clock_nanosleep, clock_gettime/getres/settime,
//! getitimer/setitimer and the POSIX timer family (SIGEV_SIGNAL and SIGEV_NONE) run on a virtual
//! guest clock; see "Guest time" below.

//! # Guest time
//!
//! Every wall clock (CLOCK_REALTIME, CLOCK_MONOTONIC, CLOCK_BOOTTIME and their coarse, raw and
//! alarm aliases) is the host clock plus a per-run virtual offset, see [`clock`]. The offset only
//! moves forward when the scheduler has nothing runnable and some waiter or timer has a deadline:
//! it jumps straight to that instant instead of sleeping, which makes deadlines deterministic and
//! fast in tests while leaving a running guest's clock equal to real elapsed time.
//!
//! A guest that calls `nanosleep` or `clock_nanosleep` (relative or TIMER_ABSTIME, on
//! CLOCK_REALTIME/CLOCK_MONOTONIC/CLOCK_BOOTTIME) blocks its thread with a deadline on that
//! timeline; the scheduler wakes it at the deadline with 0, or earlier with EINTR when a
//! deliverable signal arrives, in which case the remaining relative time is written to `rem`.
//! `getitimer`/`setitimer` and `timer_create`/`timer_settime`/`timer_gettime`/
//! `timer_getoverrun`/`timer_delete` expire on the same clock and queue their signal with
//! `SI_KERNEL` or `SI_TIMER` siginfo. POSIX timers are process-wide, are not inherited by
//! `fork` and are deleted by `execve`, like the kernel's. `clock_settime` is rejected with
//! EPERM after validating its arguments, because a guest cannot set the host clock.
//!
//! Deliberate gaps: CPU-time clocks and timers (`CLOCK_PROCESS_CPUTIME_ID`,
//! `CLOCK_THREAD_CPUTIME_ID`) are read from the host but have no timers (timer_create reports
//! ENOTSUP and clock_nanosleep EINVAL); `clock_adjtime`/`adjtimex` are absent; timerfds stay
//! host objects on the host clock and are not fast-forwarded with the guest clock; and the
//! timeout of poll/ppoll/pselect6/epoll_wait is still a host wait.
//!
//! # SVE
//!
//! The T0 SVE foundation executes integer SVE at the live architectural vector length,
//! 128..2048 bits in 128-bit steps. It is advertised only when the selected persona has
//! `Persona::sve` set, and [`sve_persona`] provides exactly that persona (baseline features
//! plus SVE, without SVE2/SME). With it, `AT_HWCAP` carries `HWCAP_SVE` and the
//! `PR_SVE_SET_VL`/`PR_SVE_GET_VL` prctls are live: `PR_SVE_SET_VL` resolves the requested
//! length and applies it to the running `CpuState` through `CpuState::set_vl_bits`, and
//! `PR_SVE_GET_VL` reports it plus `PR_SVE_VL_INHERIT`. A new image starts at the length in
//! `ROX_SVE_VL` (bits) or [`LoadConfig::sve_vl_bits`], defaulting to 256 bits. See
//! [`ProcessState::sve_set_vl`] for the full contract and the exec/ONEXEC rules.
//!
//! # Threads
//!
//! The T0 runner schedules real threads: `clone`/`clone3` with `CLONE_VM|CLONE_THREAD` create a
//! per-thread [`CpuState`](rox_state::CpuState) that shares the address space, and the runner
//! round-robins between threads at syscall safe points and every 1024 instructions. Each thread
//! keeps its own stack, `TPIDR_EL0`, signal mask/pending set/alternate stack, clear-child-tid
//! address and tid; dispositions and the `ITIMER_REAL` stay shared. See [`thread`] for the clone
//! ABI and the scheduler.
//!
//! `futex(2)` implements `WAIT`, `WAKE`, `WAIT_BITSET`, `WAKE_BITSET`, `REQUEUE`,
//! `CMP_REQUEUE`, `WAKE_OP`, the PI operations (`LOCK_PI`, `LOCK_PI2`, `TRYLOCK_PI`,
//! `UNLOCK_PI`, `WAIT_REQUEUE_PI`, `CMP_REQUEUE_PI`) and the robust-list handover on thread
//! exit (private and shared alike), which is what pthread mutexes, PI mutexes, condition
//! variables, joins and robust mutexes need. `exit` ends one thread, `exit_group` ends the
//! process, and a thread exit walks its robust list, then clears `CLONE_CHILD_CLEARTID` and
//! wakes its futex.
//!
//! Limits: an exiting owner only marks `OWNER_DIED` and wakes one waiter (there is no PI
//! priority boosting); a signal sent to a
//! thread that is blocked in a futex wakes it with `EINTR` and its handler runs at the resumed
//! pc; a thread group in which every thread is blocked with no deadline reports
//! [`UserError::Deadlock`] instead of hanging; and a thread is only preempted at instruction
//! boundaries. The T1/T2 CLI dispatchers install the same initial thread in the table and
//! schedule guest threads cooperatively at syscall returns and translated-block/region
//! boundaries (see the `rox-cli` `threading` module): `clone`/`clone3`, `futex`, per-thread
//! signals and `exit` work there too, with each thread owning a `CpuState` while the T1 code
//! cache and the T2 region cache stay shared. They still have no process table, so fork-like
//! `clone` and `execve` report `ENOSYS`; shell pipelines remain a T0 feature.
//!
//! # Processes
//!
//! The T0 runner also schedules *processes* (see [`process`] and [`runner::run_loaded`]):
//!
//! * `clone` without `CLONE_VM`, and `vfork`, create a process with its own address space, its
//!   own copy of the descriptor table and a distinct pid. The address space is a
//!   [`cow::CowSpace`]: `fork` shares every resident page through an `Arc` reference count and
//!   the first write on either side makes a private copy, so a fork costs one `Arc` per page
//!   rather than the parent's whole resident set. `vfork` is a fork whose parent stays
//!   suspended until the child execs or exits; sharing is still copy-on-write, so a child that
//!   (against the vfork contract) writes memory will not corrupt the parent.
//! * `execve` loads a new ELF into a fresh [`cow::CowSpace`] through the same loader as the
//!   initial image, rebuilding the stack, auxv, argv and envp. It follows `#!` scripts by
//!   exec'ing the interpreter with the optional shebang argument, the script path and the
//!   caller's arguments. It keeps the descriptor table except `FD_CLOEXEC` entries, resets
//!   caught signal dispositions to their default while keeping `SIG_IGN`, drops the other
//!   threads (the caller becomes the thread-group leader) and reports `ENOEXEC` for anything
//!   the loader does not recognise, which is what a shell needs to fall back to running the
//!   file itself.
//! * `wait4` and `waitid` reap exited children with a basic `rusage` (elapsed time and mapped
//!   kilobytes), honour `WNOHANG` and `WNOWAIT`, report `ECHILD` when no child matches and
//!   block the calling thread otherwise. The pid selector follows Linux: `0` selects the
//!   caller's process group, `-1` any child and `-pgid` that process group. A caught
//!   `SIGCHLD` is queued with `si_pid`, `si_status` and `CLD_EXITED`/`CLD_KILLED`; with the
//!   default disposition it is not queued, matching the kernel's behaviour of not interrupting a
//!   syscall for an ignored `SIGCHLD`.
//! * Process groups and sessions are modelled: `setpgid`/`getpgid`/`setsid`/`getsid` keep the
//!   process table's group and session ids in step with `ProcessState`, and `kill(0)` /
//!   `kill(-pgid)` deliver to every process in the group (a group whose only members are
//!   zombies still reports success). Orphans are reparented to a synthetic init (pid 1) and
//!   their status is dropped, because no guest can wait for them.
//! * A session can own a controlling terminal (see [`tty`]): `TIOCSCTTY` on a terminal
//!   descriptor makes it the session's terminal when the caller is the session leader,
//!   `TIOCSPGRP`/`TIOCGPGRP` read and write the foreground process group, and `/dev/tty`
//!   resolves to the terminal through a descriptor the emulator keeps open. A background
//!   process group that reads the terminal is stopped with `SIGTTIN`, and that writes to it
//!   with `SIGTTOU` when `TOSTOP` is set, unless the signal is ignored/blocked or the group
//!   is orphaned, in which case the call reports `EIO`; `SIGCONT` resumes it. A session
//!   leader that exits (or calls `TIOCNOTTY`) hangs the terminal up: the foreground group
//!   receives `SIGHUP` followed by `SIGCONT`. The terminal is the host one behind the guest's
//!   descriptor: by default the initial process adopts the first of stdin/stdout/stderr that
//!   is a terminal (like a login session, so a shell starts with a foreground group), and
//!   `RunOptions::controlling_terminal = false` starts with none instead.
//! * Job control is modelled: `SIGSTOP`, `SIGTSTP`, `SIGTTIN` and `SIGTTOU` (with their
//!   default action) stop the whole process — it keeps its PC and any blocked futex, sleep or
//!   child wait, is not scheduled, and stays waitable. `SIGCONT` resumes it even when blocked
//!   or ignored, discards pending stop signals and reports `CLD_CONTINUED`; a fatal signal
//!   (`SIGKILL` included) kills a stopped job. `wait4`/`waitid` accept `WUNTRACED` and
//!   `WCONTINUED` and encode stops as `(SIGSTOP << 8) | 0x7f` and continues as `0xffff`
//!   (`WIFSTOPPED`/`WSTOPSIG`/`WIFCONTINUED`), with `CLD_STOPPED`/`CLD_CONTINUED` in the
//!   `SIGCHLD`/`waitid` siginfo. A stop or continue is reported once, and `WNOWAIT` leaves it
//!   for the next wait.
//! * `ptrace(2)` traces guest processes (see [`ptrace`]): `PTRACE_TRACEME`, `PTRACE_ATTACH`,
//!   `PTRACE_DETACH`, `PTRACE_CONT`, `PTRACE_SINGLESTEP` and `PTRACE_SYSCALL` park and resume a
//!   tracee through the same stop bookkeeping as job control, so `wait4` reports
//!   `WIFSTOPPED` for every traced stop. Syscall stops carry the kernel's `SIGTRAP|0x80`
//!   `WSTOPSIG`, execve stops with `SIGTRAP`, and the arm64 register sets are the UAPI
//!   `user_pt_regs` and `user_fpsimd_state` images behind `GETREGS`/`SETREGS` and
//!   `GETREGSET`/`SETREGSET`. `NT_ARM_HW_BREAK`/`NT_ARM_HW_WATCH` expose four hardware
//!   breakpoint and two watchpoint slots as struct user_hwdebug_state, and a matching slot
//!   reports SIGTRAP with `si_code` TRAP_HWBKPT. `PEEKDATA`/`POKEDATA` read and write the
//!   stopped tracee's memory. The tracer must be the tracee's parent; tracing a single thread
//!   of a multi-threaded process is not implemented.
//! * `write`/`writev` raise the guest `SIGPIPE` when the host reports `EPIPE` (a pipe with no
//!   readers). The call still returns `EPIPE`: ignoring the signal leaves that as the result,
//!   blocking it keeps it pending, and the default action terminates the process at the next
//!   signal checkpoint.
//! * Blocking host I/O is cooperative: with more than one guest thread or process, a read,
//!   write or accept that would block the host thread yields instead, and the driver retries it
//!   after another guest made progress. That is what lets a shell pipeline read a pipe whose
//!   writer has not run yet. When nothing else can run, the retry blocks host-side as the guest
//!   expects. The T1/T2 dispatchers additionally record the descriptor and poll it, so a parked
//!   thread wakes on readiness instead of only on a timer.
//! * The root process is the loaded image; its exit ends the run and drops the remaining
//!   processes. The T0 runner models fork/execve with this module's table; the T1/T2
//!   dispatchers run every guest process as a host process (a host `fork` of the emulator, see
//!   `rox-cli`) and only the process *bookkeeping* is per-process there. An identity-mapped
//!   [`HostSpace`](rox_mem::HostSpace) cannot be copied, so the bridge forks the host process
//!   and makes the guest's `MAP_SHARED` ranges real host `MAP_SHARED` pages first: those stay
//!   shared across the fork while every private mapping keeps the kernel's copy-on-write.
//!   Both paths schedule guest *threads* cooperatively (see the Threads section).
//!
//! # Signals
//!
//! Signal delivery is implemented per thread on the T0 runner: `rt_sigaction`,
//! `rt_sigprocmask`, `rt_sigreturn`, `sigaltstack`, `kill`/`tkill`/`tgkill` and
//! `setitimer`/`getitimer` are live, and a fault (SIGSEGV/SIGBUS/SIGILL/SIGFPE/SIGTRAP) or a
//! self-directed signal enters the guest handler through a real arm64 `rt_sigframe`. See
//! [`signal`] for the frame layout and the delivery policy.
//!
//! The frame carries an `fpsimd_context` record (v0-v31, `fpcr`, `fpsr`) and, when the process
//! has SVE enabled, a sized `sve_context` record for Z/P/FFR. Large vector lengths use an
//! `extra_context` that points at space appended after the standard frame. `rt_sigreturn`
//! restores the SVE registers and the saved vector length, so a handler can run SVE at a
//! different VL and return to the interrupted one. The T1/T2 dispatchers in the CLI do not
//! consult handlers yet; delivery is wired into [`runner::run_loaded`] only.

pub mod aio;
pub mod clock;
pub mod coredump;
pub mod cow;
pub mod dynlink;
pub mod elf;
pub mod filemap;
mod host;
pub mod hostproc;
pub mod io_uring;
pub mod loader;
pub mod mounts;
mod net;
pub mod process;
pub mod procfs;
pub mod ptrace;
pub mod rootfs;
pub mod runner;
pub mod seccomp;
pub mod shuffle;
pub mod signal;
pub mod strace;
pub mod syscall;
pub mod sysfs;
pub mod thread;
pub mod tty;
pub mod vfs;

#[cfg(test)]
mod test_support;

use core::fmt;

use rox_mem::MemError;

pub use cow::CowSpace;
pub use dynlink::{LoadMode, Sysroot};
pub use elf::ElfFile;
pub use filemap::FileBytes;
pub use host::{
    EINTR, ETIMEDOUT, POLLIN, POLLOUT, PollFd, Timespec, futex_waitv_shared_host, poll_host,
    ppoll_host, raw_syscall,
};
pub use loader::{
    LoadConfig, LoadedImage, STACK_SIZE, hwcap, load_elf, load_elf_config, load_elf_into,
    load_elf_with, sme_persona, sve_persona,
};
#[cfg(target_os = "linux")]
pub use loader::{load_elf_host, load_elf_host_config};
pub use process::{
    ProcStatus, ProcessRecord, ProcessSpace, ProcessTable, ReapedChild, Rusage, WaitOutcome,
};
#[cfg(target_os = "linux")]
pub use rox_mem::HostSpace;
pub use rox_mem::{AddressSpace, Perms, VmSpace};
#[cfg(target_os = "linux")]
pub use runner::run_static_host;
pub use runner::{
    DEFAULT_STEP_BUDGET, ExitStatus, RunOptions, run_loaded, run_static, run_static_with,
};
pub use syscall::{
    FdTable, ProcessState, SyscallOutcome, SyscallResult, Syscalls, nr, syscall_name,
};
pub use thread::{Thread, ThreadContext, ThreadStatus, ThreadTable};

/// A failure before or during guest execution that is not a guest exit status.
#[derive(Debug)]
pub enum UserError {
    /// Reading the guest executable failed.
    Io {
        /// Path that failed to read.
        path: String,
        /// Underlying host error.
        source: std::io::Error,
    },
    /// The file does not start with the ELF magic.
    NotElf,
    /// The ELF header or program header table is cut short.
    Truncated,
    /// The file is not ELF64.
    ElfClass(u8),
    /// The file is not little-endian.
    ElfEndian(u8),
    /// Other rejected identification byte or header version.
    ElfIdent(&'static str),
    /// The ELF machine is not AArch64.
    ElfMachine(u16),
    /// The ELF type is neither ET_EXEC nor ET_DYN.
    ElfType(u16),
    /// A dynamic-linking feature this loader does not implement was required.
    DynamicUnsupported(&'static str),
    /// A dynamic image needs a guest sysroot and none was found.
    MissingSysroot(String),
    /// The interpreter or a `DT_NEEDED` library was not found in the sysroot.
    MissingLibrary(String),
    /// A dynamic-linking step failed, with an explanation.
    DynLink(String),
    /// The ELF structure is inconsistent.
    Malformed(&'static str),
    /// A relocation type that this loader does not implement.
    UnsupportedRelocation(u32),
    /// Guest memory could not be mapped or written while loading.
    Memory(MemError),
    /// The initial stack does not fit in the synthetic stack region.
    StackOverflow,
    /// `ROX_SVE_VL` or [`LoadConfig::sve_vl_bits`] named an unsupported SVE vector length.
    InvalidSveVl(String),
    /// The run loop reached its instruction budget.
    StepBudget(u64),
    /// Every guest thread is blocked in a futex wait that nothing can wake or time out.
    Deadlock,
}

impl UserError {
    /// Construct an I/O error naming the path.
    pub fn io(path: impl Into<String>, source: std::io::Error) -> Self {
        UserError::Io {
            path: path.into(),
            source,
        }
    }
}

impl fmt::Display for UserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UserError::Io { path, source } => write!(f, "cannot read {path}: {source}"),
            UserError::NotElf => write!(f, "not an ELF file (bad magic)"),
            UserError::Truncated => write!(f, "truncated ELF file"),
            UserError::ElfClass(1) => write!(f, "32-bit ELF is not supported (need ELF64)"),
            UserError::ElfClass(class) => write!(f, "unsupported ELF class {class} (need ELF64)"),
            UserError::ElfEndian(2) => write!(f, "big-endian ELF is not supported"),
            UserError::ElfEndian(data) => write!(f, "unsupported ELF data encoding {data}"),
            UserError::ElfIdent(what) => write!(f, "invalid ELF identification: {what}"),
            UserError::ElfMachine(machine) => write!(
                f,
                "ELF machine {machine} is not AArch64 (expected 183/EM_AARCH64)"
            ),
            UserError::ElfType(kind) => {
                write!(f, "unsupported ELF type {kind} (need ET_EXEC or ET_DYN)")
            }
            UserError::DynamicUnsupported(why) => {
                write!(f, "unsupported dynamic-linking feature: {why}")
            }
            UserError::MissingSysroot(what) => write!(
                f,
                "dynamic image needs an aarch64 guest sysroot ({what});                  install /usr/aarch64-linux-gnu or set ROX_SYSROOT"
            ),
            UserError::MissingLibrary(what) => {
                write!(f, "shared object not found in the guest sysroot: {what}")
            }
            UserError::DynLink(what) => write!(f, "dynamic link failed: {what}"),
            UserError::Malformed(what) => write!(f, "malformed ELF: {what}"),
            UserError::UnsupportedRelocation(kind) => {
                write!(f, "unsupported AArch64 relocation type {kind}")
            }
            UserError::Memory(error) => write!(f, "guest memory error while loading: {error}"),
            UserError::StackOverflow => write!(f, "initial stack does not fit"),
            UserError::InvalidSveVl(what) => write!(
                f,
                "invalid SVE vector length {what} (expected 128..2048 bits in 128-bit steps)"
            ),
            UserError::StepBudget(limit) => {
                write!(f, "guest exceeded the instruction budget of {limit}")
            }
            UserError::Deadlock => write!(
                f,
                "every guest thread is blocked and no futex wake or timeout can release it"
            ),
        }
    }
}

impl std::error::Error for UserError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            UserError::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<MemError> for UserError {
    fn from(error: MemError) -> Self {
        UserError::Memory(error)
    }
}
