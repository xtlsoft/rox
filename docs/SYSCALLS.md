# Syscall coverage (linux-user, arm64)

Generated from `crates/rox-linux-user/src/syscall/table.rs` by
`ROX_BLESS=1 cargo test -p rox-linux-user syscall_table`; do not edit by hand.
A test dispatches every row, so a syscall listed as handled cannot regress to ENOSYS.

| class | meaning |
|---|---|
| implemented | emulated by rox (possibly with host help) |
| passthrough | forwarded to the host kernel with pointer, descriptor, path and layout translation; the host decides permissions |
| stub | reports success without the kernel's effect |
| refused | always fails with the listed errno, like an unprivileged kernel |
| ENOSYS | not implemented |

Totals: implemented 181, passthrough 122, stub 2, refused 13, ENOSYS 9 (of 327).

Credentials are the host process's: `set*id`, `setgroups` and `capset` change the host credentials (T1/T2, one host process per guest process). Under the T0 engine (`--engine interp`, all guest processes in one host process) each guest process instead has emulated credentials seeded from the host's (ids, groups, capability sets), with the kernel's permission and capability-transition rules; a change stays within the process and its children, as on the other engines, but the host's file-permission checks do not follow the emulated ids.

| nr | name | class | notes |
|---:|---|---|---|
| 0 | io_setup | implemented |  |
| 1 | io_destroy | implemented |  |
| 2 | io_submit | implemented |  |
| 3 | io_cancel | implemented |  |
| 4 | io_getevents | implemented |  |
| 5 | setxattr | passthrough |  |
| 6 | lsetxattr | passthrough |  |
| 7 | fsetxattr | passthrough |  |
| 8 | getxattr | passthrough |  |
| 9 | lgetxattr | passthrough |  |
| 10 | fgetxattr | passthrough |  |
| 11 | listxattr | passthrough |  |
| 12 | llistxattr | passthrough |  |
| 13 | flistxattr | passthrough |  |
| 14 | removexattr | passthrough |  |
| 15 | lremovexattr | passthrough |  |
| 16 | fremovexattr | passthrough |  |
| 17 | getcwd | implemented |  |
| 18 | lookup_dcookie | ENOSYS | removed from Linux 6.8; the kernel itself reports ENOSYS |
| 19 | eventfd2 | implemented |  |
| 20 | epoll_create1 | implemented |  |
| 21 | epoll_ctl | implemented |  |
| 22 | epoll_pwait | implemented |  |
| 23 | dup | implemented |  |
| 24 | dup3 | implemented |  |
| 25 | fcntl | implemented |  |
| 26 | inotify_init1 | implemented |  |
| 27 | inotify_add_watch | implemented |  |
| 28 | inotify_rm_watch | implemented |  |
| 29 | ioctl | implemented |  |
| 30 | ioprio_set | implemented |  |
| 31 | ioprio_get | implemented |  |
| 32 | flock | passthrough |  |
| 33 | mknodat | passthrough |  |
| 34 | mkdirat | passthrough |  |
| 35 | unlinkat | passthrough |  |
| 36 | symlinkat | passthrough |  |
| 37 | linkat | passthrough |  |
| 38 | renameat | passthrough |  |
| 39 | umount2 | passthrough |  |
| 40 | mount | passthrough |  |
| 41 | pivot_root | passthrough |  |
| 42 | nfsservctl | ENOSYS | never implemented by the kernel; ENOSYS on real arm64 too |
| 43 | statfs | implemented |  |
| 44 | fstatfs | implemented |  |
| 45 | truncate | passthrough |  |
| 46 | ftruncate | passthrough |  |
| 47 | fallocate | passthrough |  |
| 48 | faccessat | passthrough |  |
| 49 | chdir | implemented |  |
| 50 | fchdir | implemented |  |
| 51 | chroot | refused (EPERM) | EPERM without privilege; a privileged chroot needs rootfs path resolution (WS-C) |
| 52 | fchmod | passthrough |  |
| 53 | fchmodat | passthrough |  |
| 54 | fchownat | passthrough |  |
| 55 | fchown | passthrough |  |
| 56 | openat | implemented |  |
| 57 | close | implemented |  |
| 58 | vhangup | refused (EPERM) | no CAP_SYS_TTY_CONFIG; arm64 has no vfork syscall |
| 59 | pipe2 | implemented |  |
| 60 | quotactl | ENOSYS | not emulated: quota command blocks would need per-command translation |
| 61 | getdents64 | implemented |  |
| 62 | lseek | implemented |  |
| 63 | read | implemented |  |
| 64 | write | implemented |  |
| 65 | readv | implemented |  |
| 66 | writev | implemented |  |
| 67 | pread64 | implemented |  |
| 68 | pwrite64 | implemented |  |
| 69 | preadv | implemented |  |
| 70 | pwritev | implemented |  |
| 71 | sendfile | implemented |  |
| 72 | pselect6 | implemented |  |
| 73 | ppoll | implemented |  |
| 74 | signalfd4 | implemented |  |
| 75 | vmsplice | implemented |  |
| 76 | splice | implemented |  |
| 77 | tee | implemented |  |
| 78 | readlinkat | implemented |  |
| 79 | newfstatat | implemented |  |
| 80 | fstat | implemented |  |
| 81 | sync | passthrough |  |
| 82 | fsync | passthrough |  |
| 83 | fdatasync | passthrough |  |
| 84 | sync_file_range | passthrough |  |
| 85 | timerfd_create | implemented |  |
| 86 | timerfd_settime | implemented |  |
| 87 | timerfd_gettime | implemented |  |
| 88 | utimensat | implemented |  |
| 89 | acct | passthrough |  |
| 90 | capget | passthrough |  |
| 91 | capset | passthrough |  |
| 92 | personality | implemented |  |
| 93 | exit | implemented |  |
| 94 | exit_group | implemented |  |
| 95 | waitid | implemented | handled by the runner/dispatcher |
| 96 | set_tid_address | implemented |  |
| 97 | unshare | implemented | flags 0 succeeds; any namespace is EPERM |
| 98 | futex | implemented |  |
| 99 | set_robust_list | implemented |  |
| 100 | get_robust_list | implemented |  |
| 101 | nanosleep | implemented |  |
| 102 | getitimer | implemented |  |
| 103 | setitimer | implemented |  |
| 104 | kexec_load | refused (EPERM) | refused |
| 105 | init_module | refused (EPERM) | refused: host modules are x86-64 |
| 106 | delete_module | refused (EPERM) | refused |
| 107 | timer_create | implemented |  |
| 108 | timer_gettime | implemented |  |
| 109 | timer_getoverrun | implemented |  |
| 110 | timer_settime | implemented |  |
| 111 | timer_delete | implemented |  |
| 112 | clock_settime | implemented |  |
| 113 | clock_gettime | implemented |  |
| 114 | clock_getres | implemented |  |
| 115 | clock_nanosleep | implemented |  |
| 116 | syslog | refused (EPERM) | refused like an unprivileged kernel |
| 117 | ptrace | implemented | handled by the runner/dispatcher |
| 118 | sched_setparam | passthrough |  |
| 119 | sched_setscheduler | passthrough |  |
| 120 | sched_getscheduler | passthrough |  |
| 121 | sched_getparam | passthrough |  |
| 122 | sched_setaffinity | implemented |  |
| 123 | sched_getaffinity | implemented |  |
| 124 | sched_yield | stub | no host thread to yield to |
| 125 | sched_get_priority_max | passthrough |  |
| 126 | sched_get_priority_min | passthrough |  |
| 127 | sched_rr_get_interval | passthrough |  |
| 128 | restart_syscall | refused (EINTR) | no restart block survives a guest signal frame here |
| 129 | kill | implemented |  |
| 130 | tkill | implemented |  |
| 131 | tgkill | implemented |  |
| 132 | sigaltstack | implemented |  |
| 133 | rt_sigsuspend | implemented |  |
| 134 | rt_sigaction | implemented |  |
| 135 | rt_sigprocmask | implemented |  |
| 136 | rt_sigpending | implemented |  |
| 137 | rt_sigtimedwait | implemented |  |
| 138 | rt_sigqueueinfo | implemented |  |
| 139 | rt_sigreturn | implemented |  |
| 140 | setpriority | passthrough |  |
| 141 | getpriority | passthrough |  |
| 142 | reboot | refused (EPERM) | refused: the guest must not reboot the host |
| 143 | setregid | passthrough |  |
| 144 | setgid | passthrough |  |
| 145 | setreuid | passthrough |  |
| 146 | setuid | passthrough |  |
| 147 | setresuid | passthrough |  |
| 148 | getresuid | passthrough |  |
| 149 | setresgid | passthrough |  |
| 150 | getresgid | passthrough |  |
| 151 | setfsuid | passthrough |  |
| 152 | setfsgid | passthrough |  |
| 153 | times | passthrough |  |
| 154 | setpgid | implemented |  |
| 155 | getpgid | implemented |  |
| 156 | getsid | implemented |  |
| 157 | setsid | implemented |  |
| 158 | getgroups | implemented |  |
| 159 | setgroups | passthrough |  |
| 160 | uname | implemented |  |
| 161 | sethostname | implemented |  |
| 162 | setdomainname | implemented |  |
| 163 | getrlimit | implemented |  |
| 164 | setrlimit | implemented |  |
| 165 | getrusage | passthrough |  |
| 166 | umask | passthrough |  |
| 167 | prctl | implemented |  |
| 168 | getcpu | implemented |  |
| 169 | gettimeofday | implemented |  |
| 170 | settimeofday | passthrough |  |
| 171 | adjtimex | passthrough | queries pass through; any adjustment is EPERM |
| 172 | getpid | implemented |  |
| 173 | getppid | implemented |  |
| 174 | getuid | implemented |  |
| 175 | geteuid | implemented |  |
| 176 | getgid | implemented |  |
| 177 | getegid | implemented |  |
| 178 | gettid | implemented |  |
| 179 | sysinfo | passthrough |  |
| 180 | mq_open | passthrough |  |
| 181 | mq_unlink | passthrough |  |
| 182 | mq_timedsend | passthrough |  |
| 183 | mq_timedreceive | passthrough |  |
| 184 | mq_notify | passthrough | SIGEV_SIGNAL needs host signal mirroring (T1/T2); T0 reports EINVAL |
| 185 | mq_getsetattr | passthrough |  |
| 186 | msgget | passthrough |  |
| 187 | msgctl | passthrough |  |
| 188 | msgrcv | passthrough |  |
| 189 | msgsnd | passthrough |  |
| 190 | semget | passthrough |  |
| 191 | semctl | passthrough | semid64_ds translated (88-byte arm64 vs 104-byte x86-64 layout) |
| 192 | semtimedop | passthrough |  |
| 193 | semop | passthrough |  |
| 194 | shmget | passthrough |  |
| 195 | shmctl | passthrough |  |
| 196 | shmat | implemented | host segment mapped at the guest address (T0 aliases pages, T1/T2 attach in place) |
| 197 | shmdt | implemented | detaches the attach recorded by shmat |
| 198 | socket | implemented |  |
| 199 | socketpair | implemented |  |
| 200 | bind | implemented |  |
| 201 | listen | implemented |  |
| 202 | accept | implemented |  |
| 203 | connect | implemented |  |
| 204 | getsockname | implemented |  |
| 205 | getpeername | implemented |  |
| 206 | sendto | implemented |  |
| 207 | recvfrom | implemented |  |
| 208 | setsockopt | implemented |  |
| 209 | getsockopt | implemented |  |
| 210 | shutdown | implemented |  |
| 211 | sendmsg | implemented |  |
| 212 | recvmsg | implemented |  |
| 213 | readahead | passthrough |  |
| 214 | brk | implemented |  |
| 215 | munmap | implemented |  |
| 216 | mremap | implemented |  |
| 217 | add_key | passthrough |  |
| 218 | request_key | passthrough |  |
| 219 | keyctl | passthrough | DH_COMPUTE and the PKEY_* operations report EOPNOTSUPP |
| 220 | clone | implemented | needs the thread table a runner installs |
| 221 | execve | implemented | handled by the runner/dispatcher |
| 222 | mmap | implemented |  |
| 223 | fadvise64 | passthrough |  |
| 224 | swapon | passthrough |  |
| 225 | swapoff | passthrough |  |
| 226 | mprotect | implemented |  |
| 227 | msync | implemented |  |
| 228 | mlock | implemented |  |
| 229 | munlock | implemented |  |
| 230 | mlockall | implemented |  |
| 231 | munlockall | stub | mlock is accounted, not enforced |
| 232 | mincore | implemented |  |
| 233 | madvise | implemented |  |
| 234 | remap_file_pages | ENOSYS | deprecated; not emulated |
| 235 | mbind | implemented | single-node model: validated, no effect |
| 236 | get_mempolicy | implemented |  |
| 237 | set_mempolicy | implemented |  |
| 238 | migrate_pages | implemented | single-node model |
| 239 | move_pages | implemented | single-node model |
| 240 | rt_tgsigqueueinfo | implemented |  |
| 241 | perf_event_open | ENOSYS | not emulated: host counters would measure the emulator, not the guest |
| 242 | accept4 | implemented |  |
| 243 | recvmmsg | implemented |  |
| 260 | wait4 | implemented | handled by the runner/dispatcher |
| 261 | prlimit64 | implemented |  |
| 262 | fanotify_init | passthrough |  |
| 263 | fanotify_mark | passthrough |  |
| 264 | name_to_handle_at | passthrough |  |
| 265 | open_by_handle_at | passthrough |  |
| 266 | clock_adjtime | passthrough | queries pass through; any adjustment is EPERM |
| 267 | syncfs | passthrough |  |
| 268 | setns | refused (EPERM) | refused like an unprivileged kernel |
| 269 | sendmmsg | implemented |  |
| 270 | process_vm_readv | implemented |  |
| 271 | process_vm_writev | implemented |  |
| 272 | kcmp | implemented |  |
| 273 | finit_module | refused (EPERM) | refused: host modules are x86-64 |
| 274 | sched_setattr | passthrough |  |
| 275 | sched_getattr | passthrough |  |
| 276 | renameat2 | passthrough |  |
| 277 | seccomp | implemented |  |
| 278 | getrandom | implemented |  |
| 279 | memfd_create | implemented |  |
| 280 | bpf | refused (EPERM) | refused: eBPF programs would attach to the host |
| 281 | execveat | implemented | handled by the runner/dispatcher |
| 282 | userfaultfd | ENOSYS | not emulated: faults on guest pages are not routed to a guest handler |
| 283 | membarrier | implemented |  |
| 284 | mlock2 | implemented |  |
| 285 | copy_file_range | passthrough |  |
| 286 | preadv2 | implemented |  |
| 287 | pwritev2 | implemented |  |
| 288 | pkey_mprotect | implemented |  |
| 289 | pkey_alloc | implemented |  |
| 290 | pkey_free | implemented |  |
| 291 | statx | implemented |  |
| 292 | io_pgetevents | implemented |  |
| 293 | rseq | implemented |  |
| 294 | kexec_file_load | refused (EPERM) | refused |
| 424 | pidfd_send_signal | implemented |  |
| 425 | io_uring_setup | implemented |  |
| 426 | io_uring_enter | implemented |  |
| 427 | io_uring_register | implemented |  |
| 428 | open_tree | passthrough |  |
| 429 | move_mount | passthrough |  |
| 430 | fsopen | passthrough |  |
| 431 | fsconfig | passthrough |  |
| 432 | fsmount | passthrough |  |
| 433 | fspick | passthrough |  |
| 434 | pidfd_open | implemented |  |
| 435 | clone3 | implemented | needs the thread table a runner installs |
| 436 | close_range | implemented |  |
| 437 | openat2 | implemented |  |
| 438 | pidfd_getfd | implemented |  |
| 439 | faccessat2 | passthrough |  |
| 440 | process_madvise | implemented |  |
| 441 | epoll_pwait2 | implemented |  |
| 442 | mount_setattr | passthrough |  |
| 443 | quotactl_fd | ENOSYS | not emulated: quota command blocks would need per-command translation |
| 444 | landlock_create_ruleset | passthrough |  |
| 445 | landlock_add_rule | passthrough |  |
| 446 | landlock_restrict_self | passthrough |  |
| 447 | memfd_secret | ENOSYS | not emulated (most kernels leave it disabled) |
| 448 | process_mrelease | implemented |  |
| 449 | futex_waitv | implemented |  |
| 450 | set_mempolicy_home_node | implemented | single-node model |
| 451 | cachestat | passthrough |  |
| 452 | fchmodat2 | passthrough |  |
| 453 | map_shadow_stack | refused (EOPNOTSUPP) | no GCS: arm64 reports EOPNOTSUPP without the feature |
| 454 | futex_wake | implemented | FUTEX_WAKE_BITSET on the futex scheduler |
| 455 | futex_wait | implemented | FUTEX_WAIT_BITSET on the futex scheduler |
| 456 | futex_requeue | implemented | FUTEX_CMP_REQUEUE on the futex scheduler |
| 457 | statmount | passthrough |  |
| 458 | listmount | passthrough |  |
| 459 | lsm_get_self_attr | passthrough |  |
| 460 | lsm_set_self_attr | passthrough |  |
| 461 | lsm_list_modules | passthrough |  |
| 462 | mseal | implemented |  |
| 463 | setxattrat | passthrough |  |
| 464 | getxattrat | passthrough |  |
| 465 | listxattrat | passthrough |  |
| 466 | removexattrat | passthrough |  |
| 467 | open_tree_attr | passthrough |  |
| 468 | file_getattr | passthrough |  |
| 469 | file_setattr | passthrough |  |
| 470 | listns | passthrough |  |
| 471 | rseq_slice_yield | ENOSYS | not emulated (rseq time-slice extension) |
