//! System V IPC (message queues, semaphores, shared memory) and POSIX message queues.
//!
//! All four families are host objects: the guest's `msgget`/`semget`/`shmget`/`mq_open` create
//! or find the host kernel's object, so guest processes, host processes and every rox engine
//! agree on one namespace (an arm64 PostgreSQL and an x86 `ipcs` see the same segments).
//!
//! # Structure layouts
//!
//! `ipc64_perm`, `msqid64_ds`, `shmid64_ds`, `shminfo64`, `shm_info`, `seminfo`, `msginfo`,
//! `struct sembuf`, `struct msgbuf`, `struct mq_attr` and `struct sigevent` have the same layout
//! on arm64 (asm-generic) and x86-64. `semid64_ds` does not: x86-64 pads each time stamp with an
//! unused word (104 bytes), the generic layout does not (88 bytes), so `semctl` translates it.
//!
//! # Shared memory
//!
//! `shmat` maps the host segment into the guest address space at the guest address:
//!
//! * an identity-mapped space (the T1/T2 `HostSpace`) reserves the guest range and attaches the
//!   segment over it with `SHM_REMAP`, so translated code reaches the segment directly and a
//!   host fork shares it like the kernel always does;
//! * a page-store space (the T0 `CowSpace`) attaches the segment anywhere in the host and makes
//!   the guest pages alias it ([`rox_mem::AddressSpace::alias_host_memory`]); an in-process
//!   T0 fork shares the aliased pages, and the last unmapped page detaches the host segment.
//!
//! The attach table lives in [`super::ProcessState::sysv_shm`] so `shmdt` can find the length of
//! an attach; `fork` copies it and `execve` clears it, as the kernel does.
//!
//! # Blocking
//!
//! `msgsnd`, `msgrcv`, `semop` and the `mq_timed*` calls can block. When the runner has other
//! guests to schedule ([`super::ProcessState::cooperative_io`]) the call is made non-blocking
//! and a would-block result becomes a retry, so the T0 scheduler keeps running the guest that
//! will post the message or the semaphore.

use std::rc::Rc;

use rox_mem::{AddressSpace, PAGE_SIZE, Perms, VmaKind};

use super::hostcall::{raw, x86};
use super::{RETRY_IO, Syscalls, host, read_bytes, read_bytes_into, read_cstr, write_bytes};

/// `IPC_NOWAIT`.
const IPC_NOWAIT: u64 = 0o4000;
/// `ENOMSG`: no message of the requested type.
const ENOMSG: i32 = 42;
/// Largest message a guest may send or receive through rox.
const MSG_MAX_COPY: usize = 64 << 20;

/// Common `*ctl` commands.
mod cmd {
    pub const IPC_SET: u64 = 1;
    pub const IPC_STAT: u64 = 2;
    pub const IPC_INFO: u64 = 3;
    pub const MSG_STAT: u64 = 11;
    pub const MSG_INFO: u64 = 12;
    pub const MSG_STAT_ANY: u64 = 13;
    pub const GETALL: u64 = 13;
    pub const SETALL: u64 = 17;
    pub const SEM_STAT: u64 = 18;
    pub const SEM_INFO: u64 = 19;
    pub const SEM_STAT_ANY: u64 = 20;
    pub const SHM_STAT: u64 = 13;
    pub const SHM_INFO: u64 = 14;
    pub const SHM_STAT_ANY: u64 = 15;
}

const MSQID_DS: usize = 120;
const SHMID_DS: usize = 112;
const SHMINFO64: usize = 72;
const SHM_INFO_SIZE: usize = 48;
const SEMINFO: usize = 40;
const MSGINFO: usize = 32;
const GUEST_SEMID_DS: usize = 88;
const HOST_SEMID_DS: usize = 104;
const IPC_PERM: usize = 48;

/// shmat flags.
const SHM_RDONLY: u64 = 0o10000;
const SHM_RND: u64 = 0o20000;
const SHM_REMAP: u64 = 0o40000;
const SHM_EXEC: u64 = 0o100000;
/// arm64's native `SHMLBA` is the page size.
const SHMLBA: u64 = PAGE_SIZE;

/// One System V shared-memory attach of this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShmAttach {
    /// Guest address of the attach.
    pub start: u64,
    /// Page-rounded length.
    pub len: u64,
    /// Host segment id.
    pub shmid: i32,
}

/// The host attach that backs a page-store (T0) guest attach; dropping it detaches.
struct HostShm(u64);

impl Drop for HostShm {
    fn drop(&mut self) {
        let _ = raw(x86::SHMDT, [self.0, 0, 0, 0, 0, 0]);
    }
}

/// Convert a host (x86-64) `semid64_ds` to the guest layout.
fn semid_to_guest(host: &[u8; HOST_SEMID_DS]) -> [u8; GUEST_SEMID_DS] {
    let mut out = [0u8; GUEST_SEMID_DS];
    out[..IPC_PERM].copy_from_slice(&host[..IPC_PERM]);
    // sem_otime, sem_ctime, sem_nsems, __unused3, __unused4
    for (guest, host_off) in [(48, 48), (56, 64), (64, 80), (72, 88), (80, 96)] {
        out[guest..guest + 8].copy_from_slice(&host[host_off..host_off + 8]);
    }
    out
}

/// Convert a guest `semid64_ds` to the host (x86-64) layout.
fn semid_to_host(guest: &[u8; GUEST_SEMID_DS]) -> [u8; HOST_SEMID_DS] {
    let mut out = [0u8; HOST_SEMID_DS];
    out[..IPC_PERM].copy_from_slice(&guest[..IPC_PERM]);
    for (guest_off, host_off) in [(48, 48), (56, 64), (64, 80), (72, 88), (80, 96)] {
        out[host_off..host_off + 8].copy_from_slice(&guest[guest_off..guest_off + 8]);
    }
    out
}

impl Syscalls {
    /// Whether a blocking IPC call must yield to other guests instead of blocking the host.
    fn ipc_cooperative(&self) -> bool {
        self.process.cooperative_io
    }

    // ------------------------------------------------------------ messages

    /// `msgget(2)`.
    pub(super) fn msgget(&mut self, key: u64, flags: u64) -> Result<u64, i32> {
        raw(x86::MSGGET, [key, flags, 0, 0, 0, 0])
    }

    /// `msgsnd(2)`: `struct msgbuf` is a `long` type followed by the text.
    pub(super) fn msgsnd(
        &mut self,
        mem: &mut impl AddressSpace,
        id: u64,
        msgp: u64,
        size: u64,
        flags: u64,
    ) -> Result<u64, i32> {
        if size as i64 > MSG_MAX_COPY as i64 || (size as i64) < 0 {
            return Err(host::EINVAL);
        }
        let buf = read_bytes(mem, msgp, 8 + size as usize)?;
        let coop = flags & IPC_NOWAIT == 0 && self.ipc_cooperative();
        let host_flags = if coop { flags | IPC_NOWAIT } else { flags };
        match raw(
            x86::MSGSND,
            [id, buf.as_ptr() as u64, size, host_flags, 0, 0],
        ) {
            Err(host::EAGAIN) if coop => Err(RETRY_IO),
            other => other,
        }
    }

    /// `msgrcv(2)`.
    pub(super) fn msgrcv(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let (id, msgp, size, msgtyp, flags) = (args[0], args[1], args[2], args[3], args[4]);
        if (size as i64) < 0 {
            return Err(host::EINVAL);
        }
        let size = (size as usize).min(MSG_MAX_COPY);
        // Validate the destination before a message is dequeued.
        let mut buf = read_bytes(mem, msgp, 8 + size)?;
        let coop = flags & IPC_NOWAIT == 0 && self.ipc_cooperative();
        let host_flags = if coop { flags | IPC_NOWAIT } else { flags };
        let n = match raw(
            x86::MSGRCV,
            [
                id,
                buf.as_mut_ptr() as u64,
                size as u64,
                msgtyp,
                host_flags,
                0,
            ],
        ) {
            Err(ENOMSG) if coop => return Err(RETRY_IO),
            other => other?,
        };
        write_bytes(mem, msgp, &buf[..8 + (n as usize).min(size)])?;
        Ok(n)
    }

    /// `msgctl(2)`.
    pub(super) fn msgctl(
        &mut self,
        mem: &mut impl AddressSpace,
        id: u64,
        command: u64,
        buf: u64,
    ) -> Result<u64, i32> {
        let size = match command {
            cmd::IPC_STAT | cmd::MSG_STAT | cmd::MSG_STAT_ANY | cmd::IPC_SET => MSQID_DS,
            cmd::IPC_INFO | cmd::MSG_INFO => MSGINFO,
            _ => return raw(x86::MSGCTL, [id, command, buf, 0, 0, 0]),
        };
        self.ipc_ctl_buffer(
            mem,
            x86::MSGCTL,
            id,
            command,
            buf,
            size,
            command == cmd::IPC_SET,
        )
    }

    /// A `*ctl` call whose buffer has the same layout on guest and host.
    #[allow(clippy::too_many_arguments)]
    fn ipc_ctl_buffer(
        &mut self,
        mem: &mut impl AddressSpace,
        host_nr: i64,
        id: u64,
        command: u64,
        buf: u64,
        size: usize,
        input: bool,
    ) -> Result<u64, i32> {
        let mut host_buf = if input {
            read_bytes(mem, buf, size)?
        } else {
            vec![0u8; size]
        };
        let value = raw(
            host_nr,
            [id, command, host_buf.as_mut_ptr() as u64, 0, 0, 0],
        )?;
        if !input {
            write_bytes(mem, buf, &host_buf)?;
        }
        Ok(value)
    }

    // ---------------------------------------------------------- semaphores

    /// `semget(2)`.
    pub(super) fn semget(&mut self, key: u64, nsems: u64, flags: u64) -> Result<u64, i32> {
        raw(x86::SEMGET, [key, nsems, flags, 0, 0, 0])
    }

    /// `semop(2)` and `semtimedop(2)`.
    pub(super) fn semtimedop(
        &mut self,
        mem: &mut impl AddressSpace,
        id: u64,
        sops: u64,
        nsops: u64,
        timeout: Option<u64>,
    ) -> Result<u64, i32> {
        // SEMOPM_FAST-sized requests are what callers use; the kernel caps nsops at SEMOPM
        // (500 by default), so anything this large is E2BIG on any configuration.
        if nsops == 0 {
            return Err(host::EINVAL);
        }
        if nsops > 65536 {
            return Err(host::E2BIG);
        }
        let mut ops = read_bytes(mem, sops, nsops as usize * 6)?;
        let timeout_buf = match timeout {
            Some(addr) if addr != 0 => Some(read_bytes(mem, addr, 16)?),
            _ => None,
        };
        // A cooperative wait only when the guest asked to block on every operation; a mix of
        // IPC_NOWAIT and blocking operations is left to the host so EAGAIN keeps its meaning.
        let any_nowait = ops
            .chunks_exact(6)
            .any(|op| u64::from(i16::from_le_bytes([op[4], op[5]]) as u16) & IPC_NOWAIT != 0);
        let coop = !any_nowait && timeout_buf.is_none() && self.ipc_cooperative();
        if coop {
            for op in ops.chunks_exact_mut(6) {
                let flags = u16::from_le_bytes([op[4], op[5]]) | IPC_NOWAIT as u16;
                op[4..6].copy_from_slice(&flags.to_le_bytes());
            }
        }
        let timeout_ptr = timeout_buf.as_ref().map_or(0, |t| t.as_ptr() as u64);
        match raw(
            x86::SEMTIMEDOP,
            [id, ops.as_mut_ptr() as u64, nsops, timeout_ptr, 0, 0],
        ) {
            Err(host::EAGAIN) if coop => Err(RETRY_IO),
            other => other,
        }
    }

    /// `semctl(2)`: the fourth argument is a `union semun` passed by value.
    pub(super) fn semctl(
        &mut self,
        mem: &mut impl AddressSpace,
        id: u64,
        num: u64,
        command: u64,
        arg: u64,
    ) -> Result<u64, i32> {
        match command {
            cmd::IPC_STAT | cmd::SEM_STAT | cmd::SEM_STAT_ANY => {
                let mut host_buf = [0u8; HOST_SEMID_DS];
                let value = raw(
                    x86::SEMCTL,
                    [id, num, command, host_buf.as_mut_ptr() as u64, 0, 0],
                )?;
                write_bytes(mem, arg, &semid_to_guest(&host_buf))?;
                Ok(value)
            }
            cmd::IPC_SET => {
                let mut guest = [0u8; GUEST_SEMID_DS];
                read_bytes_into(mem, arg, &mut guest)?;
                let mut host_buf = semid_to_host(&guest);
                raw(
                    x86::SEMCTL,
                    [id, num, command, host_buf.as_mut_ptr() as u64, 0, 0],
                )
            }
            cmd::IPC_INFO | cmd::SEM_INFO => {
                let mut info = [0u8; SEMINFO];
                let value = raw(
                    x86::SEMCTL,
                    [id, num, command, info.as_mut_ptr() as u64, 0, 0],
                )?;
                write_bytes(mem, arg, &info)?;
                Ok(value)
            }
            cmd::GETALL | cmd::SETALL => {
                let mut stat = [0u8; HOST_SEMID_DS];
                raw(
                    x86::SEMCTL,
                    [id, 0, cmd::IPC_STAT, stat.as_mut_ptr() as u64, 0, 0],
                )?;
                let nsems = u64::from_le_bytes(stat[80..88].try_into().unwrap()) as usize;
                if command == cmd::GETALL {
                    let mut values = vec![0u8; nsems * 2];
                    let value = raw(
                        x86::SEMCTL,
                        [id, num, command, values.as_mut_ptr() as u64, 0, 0],
                    )?;
                    write_bytes(mem, arg, &values)?;
                    Ok(value)
                } else {
                    let values = read_bytes(mem, arg, nsems * 2)?;
                    raw(
                        x86::SEMCTL,
                        [id, num, command, values.as_ptr() as u64, 0, 0],
                    )
                }
            }
            // GETVAL, GETPID, GETNCNT, GETZCNT, SETVAL, IPC_RMID and invalid commands take the
            // argument by value (or ignore it).
            _ => raw(x86::SEMCTL, [id, num, command, arg, 0, 0]),
        }
    }

    // ------------------------------------------------------- shared memory

    /// `shmget(2)`.
    pub(super) fn shmget(&mut self, key: u64, size: u64, flags: u64) -> Result<u64, i32> {
        raw(x86::SHMGET, [key, size, flags, 0, 0, 0])
    }

    /// `shmctl(2)`.
    pub(super) fn shmctl(
        &mut self,
        mem: &mut impl AddressSpace,
        id: u64,
        command: u64,
        buf: u64,
    ) -> Result<u64, i32> {
        let size = match command {
            cmd::IPC_STAT | cmd::SHM_STAT | cmd::SHM_STAT_ANY | cmd::IPC_SET => SHMID_DS,
            cmd::IPC_INFO => SHMINFO64,
            cmd::SHM_INFO => SHM_INFO_SIZE,
            _ => return raw(x86::SHMCTL, [id, command, buf, 0, 0, 0]),
        };
        self.ipc_ctl_buffer(
            mem,
            x86::SHMCTL,
            id,
            command,
            buf,
            size,
            command == cmd::IPC_SET,
        )
    }

    /// `shmat(2)`: attach the host segment at a guest address (see the module docs).
    pub(super) fn shmat(
        &mut self,
        mem: &mut impl AddressSpace,
        shmid: u64,
        addr: u64,
        flags: u64,
    ) -> Result<u64, i32> {
        let shmid = shmid as i32;
        if shmid < 0 {
            return Err(host::EINVAL);
        }
        let mut stat = [0u8; SHMID_DS];
        raw(
            x86::SHMCTL,
            [
                shmid as u64,
                cmd::IPC_STAT,
                stat.as_mut_ptr() as u64,
                0,
                0,
                0,
            ],
        )?;
        let segsz = u64::from_le_bytes(stat[48..56].try_into().unwrap());
        let len = rox_mem::page_len(segsz).ok_or(host::EINVAL)?;
        if len == 0 {
            return Err(host::EINVAL);
        }
        let mut target = addr;
        if target != 0 {
            if target & (SHMLBA - 1) != 0 {
                if flags & SHM_RND == 0 {
                    return Err(host::EINVAL);
                }
                target &= !(SHMLBA - 1);
                // Rounding a low hint down to page zero is the kernel's EINVAL.
                if target == 0 {
                    return Err(host::EINVAL);
                }
            }
        } else if flags & SHM_REMAP != 0 {
            return Err(host::EINVAL);
        }
        let mut perms = Perms::READ;
        if flags & SHM_RDONLY == 0 {
            perms |= Perms::WRITE;
        }
        if flags & SHM_EXEC != 0 {
            perms |= Perms::EXEC;
        }
        let host_flags = flags & (SHM_RDONLY | SHM_EXEC);

        // In a page-store space, attach on the host first so a refused attach (EACCES, EIDRM)
        // never disturbs the guest mappings.
        let identity = mem.host_identity();
        let host_attach = if identity {
            None
        } else {
            let at = raw(x86::SHMAT, [shmid as u64, 0, host_flags, 0, 0, 0])?;
            Some(Rc::new(HostShm(at)))
        };

        let placed = if target != 0 {
            if flags & SHM_REMAP != 0 {
                mem.map_fixed_replace_kind(target, len, perms, VmaKind::Anonymous)
            } else {
                mem.map_fixed_kind(target, len, perms, VmaKind::Anonymous)
            }
            .map(|()| target)
        } else {
            mem.map_anon_kind(len, perms, VmaKind::Anonymous)
        };
        let start = match placed {
            Ok(start) => start,
            Err(_) if target != 0 => return Err(host::EINVAL),
            Err(_) => return Err(host::ENOMEM),
        };

        let attached = match host_attach {
            None => raw(
                x86::SHMAT,
                [shmid as u64, start, host_flags | SHM_REMAP, 0, 0, 0],
            )
            .and_then(|at| {
                if at == start {
                    Ok(())
                } else {
                    Err(host::EINVAL)
                }
            }),
            Some(owner) => {
                let host_addr = owner.0 as *mut u8;
                mem.alias_host_memory(start, len, host_addr, owner)
                    .map_err(|_| host::ENOMEM)
            }
        };
        if let Err(errno) = attached {
            let _ = mem.unmap(start, len);
            return Err(errno);
        }
        // An attach over a former MAP_SHARED range replaces it; the host segment is already
        // shared across forks, so the range must not be converted to the fork arena.
        self.process.forget_shared_range(start, len);
        self.process.forget_shared_file_mappings(start, len);
        self.process
            .sysv_shm
            .retain(|a| a.start + a.len <= start || start + len <= a.start);
        self.process.sysv_shm.push(ShmAttach { start, len, shmid });
        Ok(start)
    }

    /// `shmdt(2)`: detach the attach that starts at `addr`.
    pub(super) fn shmdt(&mut self, mem: &mut impl AddressSpace, addr: u64) -> Result<u64, i32> {
        if addr & (PAGE_SIZE - 1) != 0 {
            return Err(host::EINVAL);
        }
        let Some(index) = self.process.sysv_shm.iter().position(|a| a.start == addr) else {
            return Err(host::EINVAL);
        };
        let attach = self.process.sysv_shm.remove(index);
        // Unmapping detaches: the identity space replaces the host attach with its PROT_NONE
        // reservation, and the page-store space drops the last reference to the host attach.
        mem.unmap(attach.start, attach.len)
            .map_err(|_| host::EINVAL)?;
        Ok(0)
    }

    // --------------------------------------------------------- POSIX mqueue

    /// `mq_open(2)`: the name lives in the host's mqueue namespace.
    pub(super) fn mq_open(
        &mut self,
        mem: &mut impl AddressSpace,
        name: u64,
        oflag: u64,
        mode: u64,
        attr: u64,
    ) -> Result<u64, i32> {
        let name = std::ffi::CString::new(read_cstr(mem, name)?).map_err(|_| host::EINVAL)?;
        let flags = host::open_flags_to_host(oflag as i32);
        let attr_buf = if attr != 0 && flags & host::O_CREAT != 0 {
            Some(read_bytes(mem, attr, 64)?)
        } else {
            None
        };
        let fd = raw(
            x86::MQ_OPEN,
            [
                name.as_ptr() as u64,
                flags as u32 as u64,
                mode,
                attr_buf.as_ref().map_or(0, |a| a.as_ptr() as u64),
                0,
                0,
            ],
        )?;
        let host_fd = fd as host::CInt;
        match self
            .fds
            .install_with_flags(host_fd, 0, flags & host::O_CLOEXEC != 0)
        {
            Ok(guest) => Ok(guest as u64),
            Err(errno) => {
                let _ = host::close_fd(host_fd);
                Err(errno)
            }
        }
    }

    /// `mq_unlink(2)`.
    pub(super) fn mq_unlink(&mut self, mem: &mut impl AddressSpace, name: u64) -> Result<u64, i32> {
        let name = std::ffi::CString::new(read_cstr(mem, name)?).map_err(|_| host::EINVAL)?;
        raw(x86::MQ_UNLINK, [name.as_ptr() as u64, 0, 0, 0, 0, 0])
    }

    /// The host descriptor behind a guest message-queue descriptor.
    fn mq_host_fd(&self, guest: i32) -> Result<u64, i32> {
        if self.fds.is_virtual(guest) {
            return Err(host::EBADF);
        }
        Ok(self.fds.get(guest).ok_or(host::EBADF)? as i64 as u64)
    }

    /// Read an absolute timeout and validate it the way the kernel does before waiting.
    fn mq_timeout(mem: &impl AddressSpace, addr: u64) -> Result<Option<[u8; 16]>, i32> {
        if addr == 0 {
            return Ok(None);
        }
        let mut ts = [0u8; 16];
        read_bytes_into(mem, addr, &mut ts)?;
        let sec = i64::from_le_bytes(ts[..8].try_into().unwrap());
        let nsec = i64::from_le_bytes(ts[8..].try_into().unwrap());
        if sec < 0 || !(0..1_000_000_000).contains(&nsec) {
            return Err(host::EINVAL);
        }
        Ok(Some(ts))
    }

    /// Whether a cooperative wait for `guest` must yield instead of blocking, and whether the
    /// guest's own absolute deadline has passed.
    fn mq_cooperative(&self, guest: i32) -> bool {
        let nonblock = self
            .fds
            .status_flags(guest)
            .is_some_and(|flags| flags & host::O_NONBLOCK != 0);
        !nonblock && self.ipc_cooperative()
    }

    /// The would-block outcome of a cooperative attempt: the guest's deadline (if any) decides
    /// between `ETIMEDOUT` and another retry.
    fn mq_would_block(deadline: Option<[u8; 16]>) -> i32 {
        if let Some(ts) = deadline {
            let sec = i64::from_le_bytes(ts[..8].try_into().unwrap());
            let nsec = i64::from_le_bytes(ts[8..].try_into().unwrap());
            if let Ok(now) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                let deadline = std::time::Duration::new(sec as u64, nsec as u32);
                if now >= deadline {
                    return host::ETIMEDOUT;
                }
            }
        }
        RETRY_IO
    }

    /// `mq_timedsend(2)`.
    pub(super) fn mq_timedsend(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let guest = args[0] as i32;
        let fd = self.mq_host_fd(guest)?;
        let len = args[2] as usize;
        if len > MSG_MAX_COPY {
            return Err(90 /* EMSGSIZE */);
        }
        let msg = read_bytes(mem, args[1], len)?;
        let deadline = Self::mq_timeout(mem, args[4])?;
        let coop = self.mq_cooperative(guest);
        // A zero absolute deadline makes the host attempt non-blocking.
        let zero = [0u8; 16];
        let ts = if coop { Some(zero) } else { deadline };
        match raw(
            x86::MQ_TIMEDSEND,
            [
                fd,
                msg.as_ptr() as u64,
                len as u64,
                args[3],
                ts.as_ref().map_or(0, |t| t.as_ptr() as u64),
                0,
            ],
        ) {
            Err(host::ETIMEDOUT) if coop => Err(Self::mq_would_block(deadline)),
            other => other,
        }
    }

    /// `mq_timedreceive(2)`.
    pub(super) fn mq_timedreceive(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
    ) -> Result<u64, i32> {
        let guest = args[0] as i32;
        let fd = self.mq_host_fd(guest)?;
        let len = (args[2] as usize).min(MSG_MAX_COPY);
        let mut msg = vec![0u8; len];
        let deadline = Self::mq_timeout(mem, args[4])?;
        let coop = self.mq_cooperative(guest);
        let zero = [0u8; 16];
        let ts = if coop { Some(zero) } else { deadline };
        let mut prio = [0u8; 4];
        let n = match raw(
            x86::MQ_TIMEDRECEIVE,
            [
                fd,
                msg.as_mut_ptr() as u64,
                len as u64,
                prio.as_mut_ptr() as u64,
                ts.as_ref().map_or(0, |t| t.as_ptr() as u64),
                0,
            ],
        ) {
            Err(host::ETIMEDOUT) if coop => return Err(Self::mq_would_block(deadline)),
            other => other?,
        };
        write_bytes(mem, args[1], &msg[..(n as usize).min(len)])?;
        if args[3] != 0 {
            write_bytes(mem, args[3], &prio)?;
        }
        Ok(n)
    }

    /// `mq_notify(2)`.
    ///
    /// `SIGEV_THREAD` (glibc's netlink-based thread notification) translates the netlink
    /// descriptor and the cookie buffer; `SIGEV_SIGNAL` needs the host signal to reach the
    /// guest, which only the dispatchers that mirror guest dispositions onto the host process
    /// provide, so the T0 runner reports `EINVAL` for it.
    pub(super) fn mq_notify(
        &mut self,
        mem: &mut impl AddressSpace,
        guest_fd: i32,
        sevp: u64,
    ) -> Result<u64, i32> {
        const SIGEV_SIGNAL: i32 = 0;
        const SIGEV_THREAD: i32 = 2;
        const NOTIFY_COOKIE_LEN: usize = 32;
        let fd = self.mq_host_fd(guest_fd)?;
        if sevp == 0 {
            return raw(x86::MQ_NOTIFY, [fd, 0, 0, 0, 0, 0]);
        }
        let mut sev = [0u8; 64];
        read_bytes_into(mem, sevp, &mut sev)?;
        let notify = i32::from_le_bytes(sev[12..16].try_into().unwrap());
        let mut cookie = [0u8; NOTIFY_COOKIE_LEN];
        match notify {
            SIGEV_THREAD => {
                let cookie_addr = u64::from_le_bytes(sev[..8].try_into().unwrap());
                read_bytes_into(mem, cookie_addr, &mut cookie)?;
                sev[..8].copy_from_slice(&(cookie.as_ptr() as u64).to_le_bytes());
                let sock = i32::from_le_bytes(sev[8..12].try_into().unwrap());
                let host_sock = self.mq_host_fd(sock)? as i32;
                sev[8..12].copy_from_slice(&host_sock.to_le_bytes());
            }
            SIGEV_SIGNAL if !self.process.host_signals => return Err(host::EINVAL),
            _ => {}
        }
        raw(x86::MQ_NOTIFY, [fd, sev.as_ptr() as u64, 0, 0, 0, 0])
    }

    /// `mq_getsetattr(2)`.
    pub(super) fn mq_getsetattr(
        &mut self,
        mem: &mut impl AddressSpace,
        guest_fd: i32,
        new: u64,
        old: u64,
    ) -> Result<u64, i32> {
        let fd = self.mq_host_fd(guest_fd)?;
        let new_buf = if new == 0 {
            None
        } else {
            Some(read_bytes(mem, new, 64)?)
        };
        let mut old_buf = [0u8; 64];
        raw(
            x86::MQ_GETSETATTR,
            [
                fd,
                new_buf.as_ref().map_or(0, |b| b.as_ptr() as u64),
                if old == 0 {
                    0
                } else {
                    old_buf.as_mut_ptr() as u64
                },
                0,
                0,
                0,
            ],
        )?;
        if old != 0 {
            write_bytes(mem, old, &old_buf)?;
        }
        Ok(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semid_layout_round_trips() {
        let mut guest = [0u8; GUEST_SEMID_DS];
        for (index, byte) in guest.iter_mut().enumerate() {
            *byte = index as u8;
        }
        let host = semid_to_host(&guest);
        assert_eq!(&host[48..56], &guest[48..56]);
        assert_eq!(&host[64..72], &guest[56..64]);
        assert_eq!(&host[80..88], &guest[64..72]);
        assert_eq!(semid_to_guest(&host), guest);
    }
}
