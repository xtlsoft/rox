//! Raw host system calls for the passthrough syscall families.
//!
//! The passthrough modules forward a guest call to the x86-64 host kernel after translating its
//! pointers (copying guest memory into host buffers) and descriptors. They need the raw
//! `syscall(2)` entry point with host syscall numbers, which this module wraps so that each
//! caller states its arguments as plain integers and receives the host errno on failure.

use core::ffi::c_long;

unsafe extern "C" {
    fn syscall(number: c_long, ...) -> c_long;
}

/// x86-64 host syscall numbers used by the passthrough modules.
pub(super) mod x86 {
    pub const IOCTL: i64 = 16;
    pub const SHMGET: i64 = 29;
    pub const SHMAT: i64 = 30;
    pub const SHMCTL: i64 = 31;
    pub const SEMGET: i64 = 64;
    pub const SEMCTL: i64 = 66;
    pub const SHMDT: i64 = 67;
    pub const MSGGET: i64 = 68;
    pub const MSGSND: i64 = 69;
    pub const MSGRCV: i64 = 70;
    pub const MSGCTL: i64 = 71;
    pub const SETUID: i64 = 105;
    pub const SETGID: i64 = 106;
    pub const SETREUID: i64 = 113;
    pub const SETREGID: i64 = 114;
    pub const SETGROUPS: i64 = 116;
    pub const SETRESUID: i64 = 117;
    pub const GETRESUID: i64 = 118;
    pub const SETRESGID: i64 = 119;
    pub const GETRESGID: i64 = 120;
    pub const SETFSUID: i64 = 122;
    pub const SETFSGID: i64 = 123;
    pub const CAPSET: i64 = 126;
    pub const ADJTIMEX: i64 = 159;
    pub const SETTIMEOFDAY: i64 = 164;
    pub const ACCT: i64 = 163;
    pub const SEMTIMEDOP: i64 = 220;
    pub const MQ_OPEN: i64 = 240;
    pub const MQ_UNLINK: i64 = 241;
    pub const MQ_TIMEDSEND: i64 = 242;
    pub const MQ_TIMEDRECEIVE: i64 = 243;
    pub const MQ_NOTIFY: i64 = 244;
    pub const MQ_GETSETATTR: i64 = 245;
    pub const ADD_KEY: i64 = 248;
    pub const REQUEST_KEY: i64 = 249;
    pub const KEYCTL: i64 = 250;
    pub const FANOTIFY_INIT: i64 = 300;
    pub const FANOTIFY_MARK: i64 = 301;
    pub const NAME_TO_HANDLE_AT: i64 = 303;
    pub const OPEN_BY_HANDLE_AT: i64 = 304;
    pub const CLOCK_ADJTIME: i64 = 305;
    pub const SCHED_SETATTR: i64 = 314;
    pub const SCHED_GETATTR: i64 = 315;
    // The unified 424+ range has the same numbers on every architecture.
    pub const OPEN_TREE: i64 = 428;
    pub const MOVE_MOUNT: i64 = 429;
    pub const FSOPEN: i64 = 430;
    pub const FSCONFIG: i64 = 431;
    pub const FSMOUNT: i64 = 432;
    pub const FSPICK: i64 = 433;
    pub const MOUNT_SETATTR: i64 = 442;
    pub const LANDLOCK_CREATE_RULESET: i64 = 444;
    pub const LANDLOCK_ADD_RULE: i64 = 445;
    pub const LANDLOCK_RESTRICT_SELF: i64 = 446;
    pub const CACHESTAT: i64 = 451;
    pub const STATMOUNT: i64 = 457;
    pub const LISTMOUNT: i64 = 458;
    pub const LSM_GET_SELF_ATTR: i64 = 459;
    pub const LSM_SET_SELF_ATTR: i64 = 460;
    pub const LSM_LIST_MODULES: i64 = 461;
    pub const SETXATTRAT: i64 = 463;
    pub const GETXATTRAT: i64 = 464;
    pub const LISTXATTRAT: i64 = 465;
    pub const REMOVEXATTRAT: i64 = 466;
    pub const OPEN_TREE_ATTR: i64 = 467;
    pub const FILE_GETATTR: i64 = 468;
    pub const FILE_SETATTR: i64 = 469;
    pub const LISTNS: i64 = 470;
}

/// Perform one raw host syscall and return its value, or the host errno.
pub(super) fn raw(number: i64, args: [u64; 6]) -> Result<u64, i32> {
    // SAFETY: the callers pass integers and pointers to live host buffers sized for the call;
    // the kernel validates everything else and reports a bad pointer as EFAULT.
    let ret = unsafe {
        syscall(
            number as c_long,
            args[0] as c_long,
            args[1] as c_long,
            args[2] as c_long,
            args[3] as c_long,
            args[4] as c_long,
            args[5] as c_long,
        )
    };
    if ret < 0 {
        Err(std::io::Error::last_os_error()
            .raw_os_error()
            .unwrap_or(super::host::EINVAL))
    } else {
        Ok(ret as u64)
    }
}
