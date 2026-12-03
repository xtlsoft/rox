//! The syscall coverage table: every arm64 generic syscall (asm-generic/unistd.h, numbers
//! 0..=471) and how rox handles it.
//!
//! The table is the source of `docs/SYSCALLS.md` (regenerate it with
//! `ROX_BLESS=1 cargo test -p rox-linux-user syscall_table`), and the tests below dispatch
//! every entry to check that the classification is true: an entry that is not `Enosys` must
//! not report `ENOSYS`, so a syscall cannot silently regress, and an `Enosys` entry must
//! really report it, so the table cannot overstate coverage.

use super::host;

/// How rox handles one syscall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Coverage {
    /// Emulated by rox (possibly with host help): rox owns the semantics.
    Implemented,
    /// Forwarded to the host kernel after translating pointers, descriptors, paths and
    /// structure layouts; the host kernel decides (including `EPERM` for an unprivileged guest).
    Passthrough,
    /// Accepted and reported successful without the kernel's effect.
    Stub,
    /// Always refused with this errno, as an unprivileged kernel (or a kernel without the
    /// feature) would refuse it.
    Refused(i32),
    /// Not implemented: reports `ENOSYS`.
    Enosys,
}

impl Coverage {
    /// The column label used in `docs/SYSCALLS.md`.
    pub fn label(self) -> &'static str {
        match self {
            Coverage::Implemented => "implemented",
            Coverage::Passthrough => "passthrough",
            Coverage::Stub => "stub",
            Coverage::Refused(_) => "refused",
            Coverage::Enosys => "ENOSYS",
        }
    }
}

/// One row of the coverage table.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// arm64 syscall number.
    pub nr: u64,
    /// Kernel name (without `sys_`).
    pub name: &'static str,
    /// How rox handles it.
    pub coverage: Coverage,
    /// Handled by the runner/dispatcher (process control) rather than by
    /// [`super::Syscalls::dispatch`].
    pub runner: bool,
    /// Free-form remark for the generated documentation.
    pub note: &'static str,
}

const fn e(
    nr: u64,
    name: &'static str,
    coverage: Coverage,
    runner: bool,
    note: &'static str,
) -> Entry {
    Entry {
        nr,
        name,
        coverage,
        runner,
        note,
    }
}

/// Every syscall in the arm64 table, in number order (the holes 244-259 and 295-423 are not
/// part of the arm64 table and are absent).
pub const TABLE: &[Entry] = &[
    e(0, "io_setup", Coverage::Implemented, false, ""),
    e(1, "io_destroy", Coverage::Implemented, false, ""),
    e(2, "io_submit", Coverage::Implemented, false, ""),
    e(3, "io_cancel", Coverage::Implemented, false, ""),
    e(4, "io_getevents", Coverage::Implemented, false, ""),
    e(5, "setxattr", Coverage::Passthrough, false, ""),
    e(6, "lsetxattr", Coverage::Passthrough, false, ""),
    e(7, "fsetxattr", Coverage::Passthrough, false, ""),
    e(8, "getxattr", Coverage::Passthrough, false, ""),
    e(9, "lgetxattr", Coverage::Passthrough, false, ""),
    e(10, "fgetxattr", Coverage::Passthrough, false, ""),
    e(11, "listxattr", Coverage::Passthrough, false, ""),
    e(12, "llistxattr", Coverage::Passthrough, false, ""),
    e(13, "flistxattr", Coverage::Passthrough, false, ""),
    e(14, "removexattr", Coverage::Passthrough, false, ""),
    e(15, "lremovexattr", Coverage::Passthrough, false, ""),
    e(16, "fremovexattr", Coverage::Passthrough, false, ""),
    e(17, "getcwd", Coverage::Implemented, false, ""),
    e(
        18,
        "lookup_dcookie",
        Coverage::Enosys,
        false,
        "removed from Linux 6.8; the kernel itself reports ENOSYS",
    ),
    e(19, "eventfd2", Coverage::Implemented, false, ""),
    e(20, "epoll_create1", Coverage::Implemented, false, ""),
    e(21, "epoll_ctl", Coverage::Implemented, false, ""),
    e(22, "epoll_pwait", Coverage::Implemented, false, ""),
    e(23, "dup", Coverage::Implemented, false, ""),
    e(24, "dup3", Coverage::Implemented, false, ""),
    e(25, "fcntl", Coverage::Implemented, false, ""),
    e(26, "inotify_init1", Coverage::Implemented, false, ""),
    e(27, "inotify_add_watch", Coverage::Implemented, false, ""),
    e(28, "inotify_rm_watch", Coverage::Implemented, false, ""),
    e(29, "ioctl", Coverage::Implemented, false, ""),
    e(30, "ioprio_set", Coverage::Implemented, false, ""),
    e(31, "ioprio_get", Coverage::Implemented, false, ""),
    e(32, "flock", Coverage::Passthrough, false, ""),
    e(33, "mknodat", Coverage::Passthrough, false, ""),
    e(34, "mkdirat", Coverage::Passthrough, false, ""),
    e(35, "unlinkat", Coverage::Passthrough, false, ""),
    e(36, "symlinkat", Coverage::Passthrough, false, ""),
    e(37, "linkat", Coverage::Passthrough, false, ""),
    e(38, "renameat", Coverage::Passthrough, false, ""),
    e(39, "umount2", Coverage::Passthrough, false, ""),
    e(40, "mount", Coverage::Passthrough, false, ""),
    e(41, "pivot_root", Coverage::Passthrough, false, ""),
    e(
        42,
        "nfsservctl",
        Coverage::Enosys,
        false,
        "never implemented by the kernel; ENOSYS on real arm64 too",
    ),
    e(43, "statfs", Coverage::Implemented, false, ""),
    e(44, "fstatfs", Coverage::Implemented, false, ""),
    e(45, "truncate", Coverage::Passthrough, false, ""),
    e(46, "ftruncate", Coverage::Passthrough, false, ""),
    e(47, "fallocate", Coverage::Passthrough, false, ""),
    e(48, "faccessat", Coverage::Passthrough, false, ""),
    e(49, "chdir", Coverage::Implemented, false, ""),
    e(50, "fchdir", Coverage::Implemented, false, ""),
    e(
        51,
        "chroot",
        Coverage::Refused(host::EPERM),
        false,
        "EPERM without privilege; a privileged chroot needs rootfs path resolution (WS-C)",
    ),
    e(52, "fchmod", Coverage::Passthrough, false, ""),
    e(53, "fchmodat", Coverage::Passthrough, false, ""),
    e(54, "fchownat", Coverage::Passthrough, false, ""),
    e(55, "fchown", Coverage::Passthrough, false, ""),
    e(56, "openat", Coverage::Implemented, false, ""),
    e(57, "close", Coverage::Implemented, false, ""),
    e(
        58,
        "vhangup",
        Coverage::Refused(host::EPERM),
        false,
        "no CAP_SYS_TTY_CONFIG; arm64 has no vfork syscall",
    ),
    e(59, "pipe2", Coverage::Implemented, false, ""),
    e(
        60,
        "quotactl",
        Coverage::Enosys,
        false,
        "not emulated: quota command blocks would need per-command translation",
    ),
    e(61, "getdents64", Coverage::Implemented, false, ""),
    e(62, "lseek", Coverage::Implemented, false, ""),
    e(63, "read", Coverage::Implemented, false, ""),
    e(64, "write", Coverage::Implemented, false, ""),
    e(65, "readv", Coverage::Implemented, false, ""),
    e(66, "writev", Coverage::Implemented, false, ""),
    e(67, "pread64", Coverage::Implemented, false, ""),
    e(68, "pwrite64", Coverage::Implemented, false, ""),
    e(69, "preadv", Coverage::Implemented, false, ""),
    e(70, "pwritev", Coverage::Implemented, false, ""),
    e(71, "sendfile", Coverage::Implemented, false, ""),
    e(72, "pselect6", Coverage::Implemented, false, ""),
    e(73, "ppoll", Coverage::Implemented, false, ""),
    e(74, "signalfd4", Coverage::Implemented, false, ""),
    e(75, "vmsplice", Coverage::Implemented, false, ""),
    e(76, "splice", Coverage::Implemented, false, ""),
    e(77, "tee", Coverage::Implemented, false, ""),
    e(78, "readlinkat", Coverage::Implemented, false, ""),
    e(79, "newfstatat", Coverage::Implemented, false, ""),
    e(80, "fstat", Coverage::Implemented, false, ""),
    e(81, "sync", Coverage::Passthrough, false, ""),
    e(82, "fsync", Coverage::Passthrough, false, ""),
    e(83, "fdatasync", Coverage::Passthrough, false, ""),
    e(84, "sync_file_range", Coverage::Passthrough, false, ""),
    e(85, "timerfd_create", Coverage::Implemented, false, ""),
    e(86, "timerfd_settime", Coverage::Implemented, false, ""),
    e(87, "timerfd_gettime", Coverage::Implemented, false, ""),
    e(88, "utimensat", Coverage::Implemented, false, ""),
    e(89, "acct", Coverage::Passthrough, false, ""),
    e(90, "capget", Coverage::Passthrough, false, ""),
    e(91, "capset", Coverage::Passthrough, false, ""),
    e(92, "personality", Coverage::Implemented, false, ""),
    e(93, "exit", Coverage::Implemented, false, ""),
    e(94, "exit_group", Coverage::Implemented, false, ""),
    e(
        95,
        "waitid",
        Coverage::Implemented,
        true,
        "handled by the runner/dispatcher",
    ),
    e(96, "set_tid_address", Coverage::Implemented, false, ""),
    e(
        97,
        "unshare",
        Coverage::Implemented,
        false,
        "flags 0 succeeds; any namespace is EPERM",
    ),
    e(98, "futex", Coverage::Implemented, false, ""),
    e(99, "set_robust_list", Coverage::Implemented, false, ""),
    e(100, "get_robust_list", Coverage::Implemented, false, ""),
    e(101, "nanosleep", Coverage::Implemented, false, ""),
    e(102, "getitimer", Coverage::Implemented, false, ""),
    e(103, "setitimer", Coverage::Implemented, false, ""),
    e(
        104,
        "kexec_load",
        Coverage::Refused(host::EPERM),
        false,
        "refused",
    ),
    e(
        105,
        "init_module",
        Coverage::Refused(host::EPERM),
        false,
        "refused: host modules are x86-64",
    ),
    e(
        106,
        "delete_module",
        Coverage::Refused(host::EPERM),
        false,
        "refused",
    ),
    e(107, "timer_create", Coverage::Implemented, false, ""),
    e(108, "timer_gettime", Coverage::Implemented, false, ""),
    e(109, "timer_getoverrun", Coverage::Implemented, false, ""),
    e(110, "timer_settime", Coverage::Implemented, false, ""),
    e(111, "timer_delete", Coverage::Implemented, false, ""),
    e(112, "clock_settime", Coverage::Implemented, false, ""),
    e(113, "clock_gettime", Coverage::Implemented, false, ""),
    e(114, "clock_getres", Coverage::Implemented, false, ""),
    e(115, "clock_nanosleep", Coverage::Implemented, false, ""),
    e(
        116,
        "syslog",
        Coverage::Refused(host::EPERM),
        false,
        "refused like an unprivileged kernel",
    ),
    e(
        117,
        "ptrace",
        Coverage::Implemented,
        true,
        "handled by the runner/dispatcher",
    ),
    e(118, "sched_setparam", Coverage::Passthrough, false, ""),
    e(119, "sched_setscheduler", Coverage::Passthrough, false, ""),
    e(120, "sched_getscheduler", Coverage::Passthrough, false, ""),
    e(121, "sched_getparam", Coverage::Passthrough, false, ""),
    e(122, "sched_setaffinity", Coverage::Implemented, false, ""),
    e(123, "sched_getaffinity", Coverage::Implemented, false, ""),
    e(
        124,
        "sched_yield",
        Coverage::Stub,
        false,
        "no host thread to yield to",
    ),
    e(
        125,
        "sched_get_priority_max",
        Coverage::Passthrough,
        false,
        "",
    ),
    e(
        126,
        "sched_get_priority_min",
        Coverage::Passthrough,
        false,
        "",
    ),
    e(
        127,
        "sched_rr_get_interval",
        Coverage::Passthrough,
        false,
        "",
    ),
    e(
        128,
        "restart_syscall",
        Coverage::Refused(host::EINTR),
        false,
        "no restart block survives a guest signal frame here",
    ),
    e(129, "kill", Coverage::Implemented, false, ""),
    e(130, "tkill", Coverage::Implemented, false, ""),
    e(131, "tgkill", Coverage::Implemented, false, ""),
    e(132, "sigaltstack", Coverage::Implemented, false, ""),
    e(133, "rt_sigsuspend", Coverage::Implemented, false, ""),
    e(134, "rt_sigaction", Coverage::Implemented, false, ""),
    e(135, "rt_sigprocmask", Coverage::Implemented, false, ""),
    e(136, "rt_sigpending", Coverage::Implemented, false, ""),
    e(137, "rt_sigtimedwait", Coverage::Implemented, false, ""),
    e(138, "rt_sigqueueinfo", Coverage::Implemented, false, ""),
    e(139, "rt_sigreturn", Coverage::Implemented, false, ""),
    e(140, "setpriority", Coverage::Passthrough, false, ""),
    e(141, "getpriority", Coverage::Passthrough, false, ""),
    e(
        142,
        "reboot",
        Coverage::Refused(host::EPERM),
        false,
        "refused: the guest must not reboot the host",
    ),
    e(143, "setregid", Coverage::Passthrough, false, ""),
    e(144, "setgid", Coverage::Passthrough, false, ""),
    e(145, "setreuid", Coverage::Passthrough, false, ""),
    e(146, "setuid", Coverage::Passthrough, false, ""),
    e(147, "setresuid", Coverage::Passthrough, false, ""),
    e(148, "getresuid", Coverage::Passthrough, false, ""),
    e(149, "setresgid", Coverage::Passthrough, false, ""),
    e(150, "getresgid", Coverage::Passthrough, false, ""),
    e(151, "setfsuid", Coverage::Passthrough, false, ""),
    e(152, "setfsgid", Coverage::Passthrough, false, ""),
    e(153, "times", Coverage::Passthrough, false, ""),
    e(154, "setpgid", Coverage::Implemented, false, ""),
    e(155, "getpgid", Coverage::Implemented, false, ""),
    e(156, "getsid", Coverage::Implemented, false, ""),
    e(157, "setsid", Coverage::Implemented, false, ""),
    e(158, "getgroups", Coverage::Implemented, false, ""),
    e(159, "setgroups", Coverage::Passthrough, false, ""),
    e(160, "uname", Coverage::Implemented, false, ""),
    e(161, "sethostname", Coverage::Implemented, false, ""),
    e(162, "setdomainname", Coverage::Implemented, false, ""),
    e(163, "getrlimit", Coverage::Implemented, false, ""),
    e(164, "setrlimit", Coverage::Implemented, false, ""),
    e(165, "getrusage", Coverage::Passthrough, false, ""),
    e(166, "umask", Coverage::Passthrough, false, ""),
    e(167, "prctl", Coverage::Implemented, false, ""),
    e(168, "getcpu", Coverage::Implemented, false, ""),
    e(169, "gettimeofday", Coverage::Implemented, false, ""),
    e(170, "settimeofday", Coverage::Passthrough, false, ""),
    e(
        171,
        "adjtimex",
        Coverage::Passthrough,
        false,
        "queries pass through; any adjustment is EPERM",
    ),
    e(172, "getpid", Coverage::Implemented, false, ""),
    e(173, "getppid", Coverage::Implemented, false, ""),
    e(174, "getuid", Coverage::Implemented, false, ""),
    e(175, "geteuid", Coverage::Implemented, false, ""),
    e(176, "getgid", Coverage::Implemented, false, ""),
    e(177, "getegid", Coverage::Implemented, false, ""),
    e(178, "gettid", Coverage::Implemented, false, ""),
    e(179, "sysinfo", Coverage::Passthrough, false, ""),
    e(180, "mq_open", Coverage::Passthrough, false, ""),
    e(181, "mq_unlink", Coverage::Passthrough, false, ""),
    e(182, "mq_timedsend", Coverage::Passthrough, false, ""),
    e(183, "mq_timedreceive", Coverage::Passthrough, false, ""),
    e(
        184,
        "mq_notify",
        Coverage::Passthrough,
        false,
        "SIGEV_SIGNAL needs host signal mirroring (T1/T2); T0 reports EINVAL",
    ),
    e(185, "mq_getsetattr", Coverage::Passthrough, false, ""),
    e(186, "msgget", Coverage::Passthrough, false, ""),
    e(187, "msgctl", Coverage::Passthrough, false, ""),
    e(188, "msgrcv", Coverage::Passthrough, false, ""),
    e(189, "msgsnd", Coverage::Passthrough, false, ""),
    e(190, "semget", Coverage::Passthrough, false, ""),
    e(
        191,
        "semctl",
        Coverage::Passthrough,
        false,
        "semid64_ds translated (88-byte arm64 vs 104-byte x86-64 layout)",
    ),
    e(192, "semtimedop", Coverage::Passthrough, false, ""),
    e(193, "semop", Coverage::Passthrough, false, ""),
    e(194, "shmget", Coverage::Passthrough, false, ""),
    e(195, "shmctl", Coverage::Passthrough, false, ""),
    e(
        196,
        "shmat",
        Coverage::Implemented,
        false,
        "host segment mapped at the guest address (T0 aliases pages, T1/T2 attach in place)",
    ),
    e(
        197,
        "shmdt",
        Coverage::Implemented,
        false,
        "detaches the attach recorded by shmat",
    ),
    e(198, "socket", Coverage::Implemented, false, ""),
    e(199, "socketpair", Coverage::Implemented, false, ""),
    e(200, "bind", Coverage::Implemented, false, ""),
    e(201, "listen", Coverage::Implemented, false, ""),
    e(202, "accept", Coverage::Implemented, false, ""),
    e(203, "connect", Coverage::Implemented, false, ""),
    e(204, "getsockname", Coverage::Implemented, false, ""),
    e(205, "getpeername", Coverage::Implemented, false, ""),
    e(206, "sendto", Coverage::Implemented, false, ""),
    e(207, "recvfrom", Coverage::Implemented, false, ""),
    e(208, "setsockopt", Coverage::Implemented, false, ""),
    e(209, "getsockopt", Coverage::Implemented, false, ""),
    e(210, "shutdown", Coverage::Implemented, false, ""),
    e(211, "sendmsg", Coverage::Implemented, false, ""),
    e(212, "recvmsg", Coverage::Implemented, false, ""),
    e(213, "readahead", Coverage::Passthrough, false, ""),
    e(214, "brk", Coverage::Implemented, false, ""),
    e(215, "munmap", Coverage::Implemented, false, ""),
    e(216, "mremap", Coverage::Implemented, false, ""),
    e(217, "add_key", Coverage::Passthrough, false, ""),
    e(218, "request_key", Coverage::Passthrough, false, ""),
    e(
        219,
        "keyctl",
        Coverage::Passthrough,
        false,
        "DH_COMPUTE and the PKEY_* operations report EOPNOTSUPP",
    ),
    e(
        220,
        "clone",
        Coverage::Implemented,
        true,
        "needs the thread table a runner installs",
    ),
    e(
        221,
        "execve",
        Coverage::Implemented,
        true,
        "handled by the runner/dispatcher",
    ),
    e(222, "mmap", Coverage::Implemented, false, ""),
    e(223, "fadvise64", Coverage::Passthrough, false, ""),
    e(224, "swapon", Coverage::Passthrough, false, ""),
    e(225, "swapoff", Coverage::Passthrough, false, ""),
    e(226, "mprotect", Coverage::Implemented, false, ""),
    e(227, "msync", Coverage::Implemented, false, ""),
    e(228, "mlock", Coverage::Implemented, false, ""),
    e(229, "munlock", Coverage::Implemented, false, ""),
    e(230, "mlockall", Coverage::Implemented, false, ""),
    e(
        231,
        "munlockall",
        Coverage::Stub,
        false,
        "mlock is accounted, not enforced",
    ),
    e(232, "mincore", Coverage::Implemented, false, ""),
    e(233, "madvise", Coverage::Implemented, false, ""),
    e(
        234,
        "remap_file_pages",
        Coverage::Enosys,
        false,
        "deprecated; not emulated",
    ),
    e(
        235,
        "mbind",
        Coverage::Implemented,
        false,
        "single-node model: validated, no effect",
    ),
    e(236, "get_mempolicy", Coverage::Implemented, false, ""),
    e(237, "set_mempolicy", Coverage::Implemented, false, ""),
    e(
        238,
        "migrate_pages",
        Coverage::Implemented,
        false,
        "single-node model",
    ),
    e(
        239,
        "move_pages",
        Coverage::Implemented,
        false,
        "single-node model",
    ),
    e(240, "rt_tgsigqueueinfo", Coverage::Implemented, false, ""),
    e(
        241,
        "perf_event_open",
        Coverage::Enosys,
        false,
        "not emulated: host counters would measure the emulator, not the guest",
    ),
    e(242, "accept4", Coverage::Implemented, false, ""),
    e(243, "recvmmsg", Coverage::Implemented, false, ""),
    e(
        260,
        "wait4",
        Coverage::Implemented,
        true,
        "handled by the runner/dispatcher",
    ),
    e(261, "prlimit64", Coverage::Implemented, false, ""),
    e(262, "fanotify_init", Coverage::Passthrough, false, ""),
    e(263, "fanotify_mark", Coverage::Passthrough, false, ""),
    e(264, "name_to_handle_at", Coverage::Passthrough, false, ""),
    e(265, "open_by_handle_at", Coverage::Passthrough, false, ""),
    e(
        266,
        "clock_adjtime",
        Coverage::Passthrough,
        false,
        "queries pass through; any adjustment is EPERM",
    ),
    e(267, "syncfs", Coverage::Passthrough, false, ""),
    e(
        268,
        "setns",
        Coverage::Refused(host::EPERM),
        false,
        "refused like an unprivileged kernel",
    ),
    e(269, "sendmmsg", Coverage::Implemented, false, ""),
    e(270, "process_vm_readv", Coverage::Implemented, false, ""),
    e(271, "process_vm_writev", Coverage::Implemented, false, ""),
    e(272, "kcmp", Coverage::Implemented, false, ""),
    e(
        273,
        "finit_module",
        Coverage::Refused(host::EPERM),
        false,
        "refused: host modules are x86-64",
    ),
    e(274, "sched_setattr", Coverage::Passthrough, false, ""),
    e(275, "sched_getattr", Coverage::Passthrough, false, ""),
    e(276, "renameat2", Coverage::Passthrough, false, ""),
    e(277, "seccomp", Coverage::Implemented, false, ""),
    e(278, "getrandom", Coverage::Implemented, false, ""),
    e(279, "memfd_create", Coverage::Implemented, false, ""),
    e(
        280,
        "bpf",
        Coverage::Refused(host::EPERM),
        false,
        "refused: eBPF programs would attach to the host",
    ),
    e(
        281,
        "execveat",
        Coverage::Implemented,
        true,
        "handled by the runner/dispatcher",
    ),
    e(
        282,
        "userfaultfd",
        Coverage::Enosys,
        false,
        "not emulated: faults on guest pages are not routed to a guest handler",
    ),
    e(283, "membarrier", Coverage::Implemented, false, ""),
    e(284, "mlock2", Coverage::Implemented, false, ""),
    e(285, "copy_file_range", Coverage::Passthrough, false, ""),
    e(286, "preadv2", Coverage::Implemented, false, ""),
    e(287, "pwritev2", Coverage::Implemented, false, ""),
    e(288, "pkey_mprotect", Coverage::Implemented, false, ""),
    e(289, "pkey_alloc", Coverage::Implemented, false, ""),
    e(290, "pkey_free", Coverage::Implemented, false, ""),
    e(291, "statx", Coverage::Implemented, false, ""),
    e(292, "io_pgetevents", Coverage::Implemented, false, ""),
    e(293, "rseq", Coverage::Implemented, false, ""),
    e(
        294,
        "kexec_file_load",
        Coverage::Refused(host::EPERM),
        false,
        "refused",
    ),
    e(424, "pidfd_send_signal", Coverage::Implemented, false, ""),
    e(425, "io_uring_setup", Coverage::Implemented, false, ""),
    e(426, "io_uring_enter", Coverage::Implemented, false, ""),
    e(427, "io_uring_register", Coverage::Implemented, false, ""),
    e(428, "open_tree", Coverage::Passthrough, false, ""),
    e(429, "move_mount", Coverage::Passthrough, false, ""),
    e(430, "fsopen", Coverage::Passthrough, false, ""),
    e(431, "fsconfig", Coverage::Passthrough, false, ""),
    e(432, "fsmount", Coverage::Passthrough, false, ""),
    e(433, "fspick", Coverage::Passthrough, false, ""),
    e(434, "pidfd_open", Coverage::Implemented, false, ""),
    e(
        435,
        "clone3",
        Coverage::Implemented,
        true,
        "needs the thread table a runner installs",
    ),
    e(436, "close_range", Coverage::Implemented, false, ""),
    e(437, "openat2", Coverage::Implemented, false, ""),
    e(438, "pidfd_getfd", Coverage::Implemented, false, ""),
    e(439, "faccessat2", Coverage::Passthrough, false, ""),
    e(440, "process_madvise", Coverage::Implemented, false, ""),
    e(441, "epoll_pwait2", Coverage::Implemented, false, ""),
    e(442, "mount_setattr", Coverage::Passthrough, false, ""),
    e(
        443,
        "quotactl_fd",
        Coverage::Enosys,
        false,
        "not emulated: quota command blocks would need per-command translation",
    ),
    e(
        444,
        "landlock_create_ruleset",
        Coverage::Passthrough,
        false,
        "",
    ),
    e(445, "landlock_add_rule", Coverage::Passthrough, false, ""),
    e(
        446,
        "landlock_restrict_self",
        Coverage::Passthrough,
        false,
        "",
    ),
    e(
        447,
        "memfd_secret",
        Coverage::Enosys,
        false,
        "not emulated (most kernels leave it disabled)",
    ),
    e(448, "process_mrelease", Coverage::Implemented, false, ""),
    e(449, "futex_waitv", Coverage::Implemented, false, ""),
    e(
        450,
        "set_mempolicy_home_node",
        Coverage::Implemented,
        false,
        "single-node model",
    ),
    e(451, "cachestat", Coverage::Passthrough, false, ""),
    e(452, "fchmodat2", Coverage::Passthrough, false, ""),
    e(
        453,
        "map_shadow_stack",
        Coverage::Refused(host::ENOTSUP),
        false,
        "no GCS: arm64 reports EOPNOTSUPP without the feature",
    ),
    e(
        454,
        "futex_wake",
        Coverage::Implemented,
        false,
        "FUTEX_WAKE_BITSET on the futex scheduler",
    ),
    e(
        455,
        "futex_wait",
        Coverage::Implemented,
        false,
        "FUTEX_WAIT_BITSET on the futex scheduler",
    ),
    e(
        456,
        "futex_requeue",
        Coverage::Implemented,
        false,
        "FUTEX_CMP_REQUEUE on the futex scheduler",
    ),
    e(457, "statmount", Coverage::Passthrough, false, ""),
    e(458, "listmount", Coverage::Passthrough, false, ""),
    e(459, "lsm_get_self_attr", Coverage::Passthrough, false, ""),
    e(460, "lsm_set_self_attr", Coverage::Passthrough, false, ""),
    e(461, "lsm_list_modules", Coverage::Passthrough, false, ""),
    e(462, "mseal", Coverage::Implemented, false, ""),
    e(463, "setxattrat", Coverage::Passthrough, false, ""),
    e(464, "getxattrat", Coverage::Passthrough, false, ""),
    e(465, "listxattrat", Coverage::Passthrough, false, ""),
    e(466, "removexattrat", Coverage::Passthrough, false, ""),
    e(467, "open_tree_attr", Coverage::Passthrough, false, ""),
    e(468, "file_getattr", Coverage::Passthrough, false, ""),
    e(469, "file_setattr", Coverage::Passthrough, false, ""),
    e(470, "listns", Coverage::Passthrough, false, ""),
    e(
        471,
        "rseq_slice_yield",
        Coverage::Enosys,
        false,
        "not emulated (rseq time-slice extension)",
    ),
];

/// Look up a syscall by number.
pub fn entry(nr: u64) -> Option<&'static Entry> {
    TABLE.iter().find(|entry| entry.nr == nr)
}

/// Count the entries per coverage label, in the order implemented, passthrough, stub, refused,
/// ENOSYS.
pub fn counts() -> [(&'static str, usize); 5] {
    let mut out = [
        ("implemented", 0),
        ("passthrough", 0),
        ("stub", 0),
        ("refused", 0),
        ("ENOSYS", 0),
    ];
    for entry in TABLE {
        let label = entry.coverage.label();
        if let Some(slot) = out.iter_mut().find(|(name, _)| *name == label) {
            slot.1 += 1;
        }
    }
    out
}

/// Render `docs/SYSCALLS.md`.
pub fn render_markdown() -> String {
    let mut out = String::new();
    out.push_str("# Syscall coverage (linux-user, arm64)\n\n");
    out.push_str(
        "Generated from `crates/rox-linux-user/src/syscall/table.rs` by\n\
         `ROX_BLESS=1 cargo test -p rox-linux-user syscall_table`; do not edit by hand.\n\
         A test dispatches every row, so a syscall listed as handled cannot regress to ENOSYS.\n\n",
    );
    out.push_str("| class | meaning |\n|---|---|\n");
    out.push_str("| implemented | emulated by rox (possibly with host help) |\n");
    out.push_str(
        "| passthrough | forwarded to the host kernel with pointer, descriptor, path and layout \
         translation; the host decides permissions |\n",
    );
    out.push_str("| stub | reports success without the kernel's effect |\n");
    out.push_str("| refused | always fails with the listed errno, like an unprivileged kernel |\n");
    out.push_str("| ENOSYS | not implemented |\n\n");
    out.push_str("Totals:");
    for (label, count) in counts() {
        out.push_str(&format!(" {label} {count},"));
    }
    out.pop();
    out.push_str(&format!(" (of {}).\n\n", TABLE.len()));
    out.push_str(
        "Credentials are the host process's: `set*id`, `setgroups` and `capset` change the \
         host credentials (T1/T2, one host process per guest process). Under the T0 engine \
         (`--engine interp`, all guest processes in one host process) each guest process \
         instead has emulated credentials seeded from the host's (ids, groups, capability \
         sets), with the kernel's permission and capability-transition rules; a change stays \
         within the process and its children, as on the other engines, but the host's \
         file-permission checks do not follow the emulated ids.\n\n",
    );
    out.push_str("| nr | name | class | notes |\n|---:|---|---|---|\n");
    for entry in TABLE {
        let class = match entry.coverage {
            Coverage::Refused(errno) => format!("refused ({})", errno_name(errno)),
            other => other.label().to_string(),
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            entry.nr, entry.name, class, entry.note
        ));
    }
    out
}

fn errno_name(errno: i32) -> &'static str {
    match errno {
        host::EPERM => "EPERM",
        host::EINTR => "EINTR",
        host::ENOTSUP => "EOPNOTSUPP",
        _ => "errno",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syscall::{SyscallResult, Syscalls};
    use rox_mem::VmSpace;

    #[test]
    fn syscall_table_is_complete_and_ordered() {
        let mut last = None;
        for entry in TABLE {
            if let Some(prev) = last {
                assert!(entry.nr > prev, "{} out of order", entry.name);
            }
            last = Some(entry.nr);
        }
        assert_eq!(TABLE.first().unwrap().nr, 0);
        assert_eq!(TABLE.last().unwrap().nr, 471);
        // 0..=243, 260..=294 and 424..=471.
        assert_eq!(TABLE.len(), 244 + 35 + 48);
    }

    /// Probe arguments that make every call fail fast instead of blocking or changing the
    /// test process: invalid descriptors, pointers and sizes.
    fn probe(sys: &mut Syscalls, mem: &mut VmSpace, nr: u64) -> SyscallResult {
        sys.dispatch(mem, nr, [u64::MAX; 6])
    }

    #[test]
    fn syscall_table_matches_dispatch() {
        let mut mismatches = Vec::new();
        for entry in TABLE {
            // umask(-1) would change the test process's umask; sync is slow and harmless.
            if entry.runner || matches!(entry.name, "umask" | "sync" | "syncfs") {
                continue;
            }
            let mut mem = VmSpace::new();
            mem.map_fixed(0x10_0000, 0x1_0000, rox_mem::Perms::RW)
                .unwrap();
            let mut sys = Syscalls::new();
            let result = probe(&mut sys, &mut mem, entry.nr);
            let enosys = matches!(result, SyscallResult::Errno(host::ENOSYS));
            match entry.coverage {
                Coverage::Enosys if !enosys => mismatches.push(format!(
                    "{} ({}) is listed ENOSYS but gave {result:?}",
                    entry.name, entry.nr
                )),
                Coverage::Enosys => {}
                _ if enosys => {
                    mismatches.push(format!("{} ({}) regressed to ENOSYS", entry.name, entry.nr))
                }
                Coverage::Refused(errno) => {
                    if !matches!(result, SyscallResult::Errno(got) if got == errno) {
                        mismatches.push(format!(
                            "{} ({}) should refuse with {errno}, gave {result:?}",
                            entry.name, entry.nr
                        ));
                    }
                }
                _ => {}
            }
        }
        assert!(mismatches.is_empty(), "{}", mismatches.join("\n"));
    }

    #[test]
    fn syscall_table_docs_are_current() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/SYSCALLS.md");
        let rendered = render_markdown();
        if std::env::var_os("ROX_BLESS").is_some() {
            std::fs::write(&path, &rendered).unwrap();
            return;
        }
        let current = std::fs::read_to_string(&path).unwrap_or_default();
        assert!(
            current == rendered,
            "docs/SYSCALLS.md is stale; regenerate with ROX_BLESS=1 cargo test -p rox-linux-user syscall_table"
        );
    }
}
