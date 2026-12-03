//! Dispatch for the syscall families added after the original table: System V IPC, POSIX
//! message queues, keys, fanotify, file handles, clock adjustment, `sched_*attr`,
//! `io_pgetevents`, the mount API, futex2, the 442+ range, the administrative calls and the
//! single-node memory-policy calls. The main dispatcher falls through to [`Syscalls::dispatch_extra`]
//! for every number it does not handle itself.

use rox_mem::AddressSpace;

use super::hostcall::x86;
use super::{SyscallError, Syscalls, host, nr};

impl Syscalls {
    pub(super) fn dispatch_extra(
        &mut self,
        mem: &mut impl AddressSpace,
        number: u64,
        args: [u64; 6],
    ) -> Result<u64, SyscallError> {
        let value = match number {
            nr::MSGGET => self.msgget(args[0], args[1])?,
            nr::MSGSND => self.msgsnd(mem, args[0], args[1], args[2], args[3])?,
            nr::MSGRCV => self.msgrcv(mem, args)?,
            nr::MSGCTL => self.msgctl(mem, args[0], args[1], args[2])?,
            nr::SEMGET => self.semget(args[0], args[1], args[2])?,
            nr::SEMOP => self.semtimedop(mem, args[0], args[1], args[2], None)?,
            nr::SEMTIMEDOP => self.semtimedop(mem, args[0], args[1], args[2], Some(args[3]))?,
            nr::SEMCTL => self.semctl(mem, args[0], args[1], args[2], args[3])?,
            nr::SHMGET => self.shmget(args[0], args[1], args[2])?,
            nr::SHMCTL => self.shmctl(mem, args[0], args[1], args[2])?,
            nr::SHMAT => self.shmat(mem, args[0], args[1], args[2])?,
            nr::SHMDT => self.shmdt(mem, args[0])?,
            nr::MQ_OPEN => self.mq_open(mem, args[0], args[1], args[2], args[3])?,
            nr::MQ_UNLINK => self.mq_unlink(mem, args[0])?,
            nr::MQ_TIMEDSEND => self.mq_timedsend(mem, args)?,
            nr::MQ_TIMEDRECEIVE => self.mq_timedreceive(mem, args)?,
            nr::MQ_NOTIFY => self.mq_notify(mem, args[0] as i32, args[1])?,
            nr::MQ_GETSETATTR => self.mq_getsetattr(mem, args[0] as i32, args[1], args[2])?,
            nr::ADD_KEY => self.add_key(mem, args)?,
            nr::REQUEST_KEY => self.request_key(mem, args)?,
            nr::KEYCTL => self.keyctl(mem, args)?,
            nr::FANOTIFY_INIT => self.fanotify_init(args[0], args[1])?,
            nr::FANOTIFY_MARK => self.fanotify_mark(mem, args)?,
            nr::NAME_TO_HANDLE_AT => self.name_to_handle_at(mem, args)?,
            nr::OPEN_BY_HANDLE_AT => {
                self.open_by_handle_at(mem, args[0] as i32, args[1], args[2] as i32)?
            }
            nr::ADJTIMEX => self.adjtime(mem, None, args[0])?,
            nr::CLOCK_ADJTIME => self.adjtime(mem, Some(args[0] as i32), args[1])?,
            nr::SCHED_SETATTR => self.sched_setattr(mem, args[0] as i32, args[1], args[2])?,
            nr::SCHED_GETATTR => self.sched_getattr(mem, args)?,
            nr::IO_PGETEVENTS => self.io_pgetevents(mem, args)?,
            nr::OPEN_TREE => self.open_tree(mem, args, false)?,
            nr::OPEN_TREE_ATTR => self.open_tree(mem, args, true)?,
            nr::MOVE_MOUNT => self.move_mount(mem, args)?,
            nr::FSOPEN => self.fsopen(mem, args[0], args[1])?,
            nr::FSCONFIG => self.fsconfig(mem, args)?,
            nr::FSMOUNT => self.fsmount(args[0] as i32, args[1], args[2])?,
            nr::FSPICK => self.fspick(mem, args)?,
            nr::MOUNT_SETATTR => self.mount_setattr(mem, args)?,
            nr::MOUNT => self.mount(mem, args)?,
            // x86-64: umount2 166, pivot_root 155, swapon 167, swapoff 168.
            nr::UMOUNT2 => self.path_admin(mem, 166, args, false)?,
            nr::PIVOT_ROOT => self.path_admin(mem, 155, args, true)?,
            nr::SWAPON => self.path_admin(mem, 167, args, false)?,
            nr::SWAPOFF => self.path_admin(mem, 168, args, false)?,
            nr::ACCT => self.path_admin(mem, x86::ACCT, args, false)?,
            nr::SETTIMEOFDAY => self.settimeofday(mem, args[0], args[1])?,
            nr::CACHESTAT => self.cachestat(mem, args)?,
            nr::FUTEX_WAKE => self.futex_wake(mem, args)?,
            nr::FUTEX_WAIT => self.futex_wait(mem, args)?,
            nr::FUTEX_REQUEUE => self.futex_requeue(mem, args)?,
            nr::STATMOUNT => self.statmount(mem, args)?,
            nr::LISTMOUNT => self.listmount(mem, args)?,
            nr::LISTNS => self.listns(mem, args)?,
            nr::LSM_GET_SELF_ATTR => self.lsm_get(mem, args, false)?,
            nr::LSM_LIST_MODULES => self.lsm_get(mem, args, true)?,
            nr::LSM_SET_SELF_ATTR => self.lsm_set(mem, args)?,
            nr::SETXATTRAT | nr::GETXATTRAT | nr::LISTXATTRAT | nr::REMOVEXATTRAT => {
                self.xattrat(mem, number, args)?
            }
            nr::FILE_GETATTR => self.file_attr(mem, args, false)?,
            nr::FILE_SETATTR => self.file_attr(mem, args, true)?,
            nr::LANDLOCK_CREATE_RULESET => self.landlock_create_ruleset(mem, args)?,
            nr::LANDLOCK_ADD_RULE => self.landlock_add_rule(mem, args)?,
            nr::LANDLOCK_RESTRICT_SELF => self.landlock_restrict_self(args[0] as i32, args[1])?,
            nr::MBIND => self.mbind(mem, args)?,
            nr::MIGRATE_PAGES => self.migrate_pages(args[0] as i32)?,
            nr::MOVE_PAGES => self.move_pages(mem, args)?,
            nr::SET_MEMPOLICY_HOME_NODE => self.set_mempolicy_home_node(mem, args)?,
            nr::MLOCK2 => self.mlock2(mem, args)?,
            nr::PROCESS_MRELEASE => self.process_mrelease(args[0] as i32, args[1])?,
            nr::CHROOT => {
                // A privileged chroot would have to re-root rox's own path resolution.
                return Err(host::EPERM.into());
            }
            nr::REBOOT
            | nr::KEXEC_LOAD
            | nr::KEXEC_FILE_LOAD
            | nr::INIT_MODULE
            | nr::FINIT_MODULE
            | nr::DELETE_MODULE
            | nr::BPF => return Err(host::EPERM.into()),
            nr::RESTART_SYSCALL => return Err(host::EINTR.into()),
            nr::MAP_SHADOW_STACK => return Err(host::ENOTSUP.into()),
            _ => return Err(SyscallError::Errno(host::ENOSYS)),
        };
        Ok(value)
    }
}
