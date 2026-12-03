//! Real credentials: the `set*id`, `setgroups` and `capset` families pass through to the host.
//!
//! rox runs the guest under the host process's credentials, so the host kernel is the only
//! party that can decide whether a credential change is allowed: an unprivileged guest gets the
//! kernel's `EPERM` (as under qemu-user), and a privileged one really changes identity, which
//! the host then enforces on every file the guest opens. The calls are raw per-thread host
//! syscalls, exactly what the guest's own C library issues on each of its threads.
//!
//! The guest-visible ids are read back from the host after every change and on every
//! `get*id`, so `getuid`, `getresuid`, `/proc/self/status` and the host's view never disagree.
//! The T0 runner hosts every guest process in one host process, so there a credential change
//! by one guest process is seen by all of them (documented in `docs/SYSCALLS.md`).
//!
//! # Fake root
//!
//! With fake root (`ProcessState::fake_root`: `--fake-root`, like `proot -0`) the guest starts as uid
//! and gid 0 and the credential calls change a per-process emulated credential set
//! ([`FakeCreds`]) with the kernel's permission rules instead of the host's: a fake root may
//! become any user, which is what lets `apt` drop privileges to `_apt`, and after dropping it
//! is refused like any unprivileged process. The host credentials never change.

use rox_mem::AddressSpace;

use super::hostcall::{raw, x86};
use super::{Syscalls, host, nr, read_bytes, write_bytes};

/// `NGROUPS_MAX`.
const NGROUPS_MAX: u64 = 65536;

/// One emulated id set: real, effective, saved and filesystem id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct IdSet {
    pub real: u32,
    pub effective: u32,
    pub saved: u32,
    pub fs: u32,
}

/// An emulated capability set (inheritable, permitted, effective), one bit per capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Caps {
    pub inheritable: u64,
    pub permitted: u64,
    pub effective: u64,
}

/// `CAP_SETGID` and `CAP_SETUID`.
const CAP_SETGID: u64 = 1 << 6;
const CAP_SETUID: u64 = 1 << 7;

/// The emulated credentials of a process: a fake-root process (`--fake-root`), or any process
/// under the T0 (interpreter) runner, where all guest processes share one host process and so
/// cannot share its real credentials.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FakeCreds {
    pub uid: IdSet,
    pub gid: IdSet,
    pub groups: Vec<u32>,
    /// The emulated capability sets; `None` under fake root, where capabilities are bookkeeping.
    pub caps: Option<Caps>,
}

impl FakeCreds {
    /// Credentials seeded from the host process, for the T0 runner.
    fn from_host() -> FakeCreds {
        let set = |ids: [u32; 3], fs: Result<u64, i32>| IdSet {
            real: ids[0],
            effective: ids[1],
            saved: ids[2],
            fs: fs.map_or(ids[1], |old| old as u32),
        };
        let uid = set(
            host_res(x86::GETRESUID),
            raw(x86::SETFSUID, [u64::from(KEEP), 0, 0, 0, 0, 0]),
        );
        let gid = set(
            host_res(x86::GETRESGID),
            raw(x86::SETFSGID, [u64::from(KEEP), 0, 0, 0, 0, 0]),
        );
        let groups = host::getgroups_host().unwrap_or_else(|_| vec![gid.real]);
        let mut header = [0u8; 8];
        header[0..4].copy_from_slice(&0x2008_0522u32.to_le_bytes());
        let mut data = [0u8; 24];
        let caps = host::capget_host(&mut header, &mut data)
            .ok()
            .map(|()| {
                let word =
                    |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
                let join = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
                // Each struct is { effective, permitted, inheritable }.
                Caps {
                    effective: join(word(0), word(3)),
                    permitted: join(word(1), word(4)),
                    inheritable: join(word(2), word(5)),
                }
            })
            .unwrap_or_default();
        FakeCreds {
            uid,
            gid,
            groups,
            caps: Some(caps),
        }
    }

    /// Whether the process may change user ids as a privileged one.
    fn privileged_uid(&self) -> bool {
        self.caps.map_or(self.uid.effective == 0, |caps| {
            caps.effective & CAP_SETUID != 0
        })
    }

    /// Whether the process may change group ids and groups as a privileged one.
    fn privileged_gid(&self) -> bool {
        self.caps.map_or(self.uid.effective == 0, |caps| {
            caps.effective & CAP_SETGID != 0
        })
    }

    /// The kernel's capability adjustment after the user ids changed from `old` to the current
    /// ones (`cap_emulate_setxuid`).
    fn adjust_caps(&mut self, old: IdSet) {
        let Some(caps) = self.caps.as_mut() else {
            return;
        };
        let new = self.uid;
        if old.ids().contains(&0) && !new.ids().contains(&0) {
            caps.permitted = 0;
            caps.effective = 0;
        }
        if old.effective == 0 && new.effective != 0 {
            caps.effective = 0;
        }
        if old.effective != 0 && new.effective == 0 {
            caps.effective = caps.permitted;
        }
    }
}

/// `-1`: leave this id unchanged.
const KEEP: u32 = u32::MAX;

impl IdSet {
    fn ids(&self) -> [u32; 3] {
        [self.real, self.effective, self.saved]
    }

    /// Whether an unprivileged caller may switch to `id`.
    fn allows(&self, id: u32) -> bool {
        id == self.real || id == self.effective || id == self.saved
    }

    /// `setuid`/`setgid`.
    fn set_id(&mut self, id: u32, privileged: bool) -> Result<(), i32> {
        if id == KEEP {
            return Err(host::EINVAL);
        }
        if privileged {
            *self = IdSet {
                real: id,
                effective: id,
                saved: id,
                fs: id,
            };
        } else if id == self.real || id == self.saved {
            self.effective = id;
            self.fs = id;
        } else {
            return Err(host::EPERM);
        }
        Ok(())
    }

    /// `setreuid`/`setregid`.
    fn set_re(&mut self, real: u32, effective: u32, privileged: bool) -> Result<(), i32> {
        let old = *self;
        if !privileged {
            if real != KEEP && real != old.real && real != old.effective {
                return Err(host::EPERM);
            }
            if effective != KEEP && !old.allows(effective) {
                return Err(host::EPERM);
            }
        }
        if real != KEEP {
            self.real = real;
        }
        if effective != KEEP {
            self.effective = effective;
        }
        if real != KEEP || (effective != KEEP && effective != old.real) {
            self.saved = self.effective;
        }
        self.fs = self.effective;
        Ok(())
    }

    /// `setresuid`/`setresgid`.
    fn set_res(&mut self, ids: [u32; 3], privileged: bool) -> Result<(), i32> {
        if !privileged && ids.iter().any(|&id| id != KEEP && !self.allows(id)) {
            return Err(host::EPERM);
        }
        if ids[0] != KEEP {
            self.real = ids[0];
        }
        if ids[1] != KEEP {
            self.effective = ids[1];
        }
        if ids[2] != KEEP {
            self.saved = ids[2];
        }
        self.fs = self.effective;
        Ok(())
    }

    /// `setfsuid`/`setfsgid`: always returns the previous filesystem id.
    fn set_fs(&mut self, id: u32, privileged: bool) -> u32 {
        let old = self.fs;
        if id != KEEP && (privileged || self.allows(id) || id == self.fs) {
            self.fs = id;
        }
        old
    }
}

/// Read the host's real, effective and saved ids (`getresuid`/`getresgid`).
fn host_res(number: i64) -> [u32; 3] {
    let mut ids = [0u32; 3];
    let base = ids.as_mut_ptr();
    // The three out-pointers address distinct elements of `ids`.
    let _ = raw(
        number,
        [
            base as u64,
            base.wrapping_add(1) as u64,
            base.wrapping_add(2) as u64,
            0,
            0,
            0,
        ],
    );
    ids
}

impl Syscalls {
    /// Re-read the host credentials into the process state and return
    /// `([ruid, euid, suid], [rgid, egid, sgid])`.
    pub(super) fn creds_refresh(&mut self) -> ([u32; 3], [u32; 3]) {
        if let Some(fake) = self.fake_creds() {
            let (uids, gids) = (fake.uid.ids(), fake.gid.ids());
            self.process.uid = uids[0];
            self.process.euid = uids[1];
            self.process.gid = gids[0];
            self.process.egid = gids[1];
            return (uids, gids);
        }
        let uids = host_res(x86::GETRESUID);
        let gids = host_res(x86::GETRESGID);
        self.process.uid = uids[0];
        self.process.euid = uids[1];
        self.process.gid = gids[0];
        self.process.egid = gids[1];
        (uids, gids)
    }

    /// `setuid`, `setgid`, `setreuid`, `setregid`, `setresuid`, `setresgid`, `setfsuid` and
    /// `setfsgid`, forwarded to the host kernel.
    /// The emulated credentials when fake root is on (created as root on first use).
    pub(super) fn fake_creds(&mut self) -> Option<&mut FakeCreds> {
        if self.process.fake_creds.is_none() {
            if self.process.fake_root {
                self.process.fake_creds = Some(FakeCreds {
                    groups: vec![0],
                    ..FakeCreds::default()
                });
            } else if self.process.emulated_creds {
                self.process.fake_creds = Some(FakeCreds::from_host());
            }
        }
        self.process.fake_creds.as_mut()
    }

    /// The fake-root form of [`Syscalls::set_ids`].
    fn set_fake_ids(&mut self, number: u64, args: [u64; 6]) -> Option<Result<u64, i32>> {
        let fake = self.fake_creds()?;
        let (puid, pgid) = (fake.privileged_uid(), fake.privileged_gid());
        let old_uid = fake.uid;
        let ids = [args[0] as u32, args[1] as u32, args[2] as u32];
        let result = match number {
            nr::SETUID => fake.uid.set_id(ids[0], puid).map(|()| 0),
            nr::SETGID => fake.gid.set_id(ids[0], pgid).map(|()| 0),
            nr::SETREUID => fake.uid.set_re(ids[0], ids[1], puid).map(|()| 0),
            nr::SETREGID => fake.gid.set_re(ids[0], ids[1], pgid).map(|()| 0),
            nr::SETRESUID => fake.uid.set_res(ids, puid).map(|()| 0),
            nr::SETRESGID => fake.gid.set_res(ids, pgid).map(|()| 0),
            nr::SETFSUID => Ok(u64::from(fake.uid.set_fs(ids[0], puid))),
            nr::SETFSGID => Ok(u64::from(fake.gid.set_fs(ids[0], pgid))),
            _ => Err(host::ENOSYS),
        };
        fake.adjust_caps(old_uid);
        self.creds_refresh();
        Some(result)
    }

    pub(super) fn set_ids(&mut self, number: u64, args: [u64; 6]) -> Result<u64, i32> {
        if let Some(result) = self.set_fake_ids(number, args) {
            return result;
        }
        let host_nr = match number {
            nr::SETUID => x86::SETUID,
            nr::SETGID => x86::SETGID,
            nr::SETREUID => x86::SETREUID,
            nr::SETREGID => x86::SETREGID,
            nr::SETRESUID => x86::SETRESUID,
            nr::SETRESGID => x86::SETRESGID,
            nr::SETFSUID => x86::SETFSUID,
            nr::SETFSGID => x86::SETFSGID,
            _ => return Err(host::ENOSYS),
        };
        // uid_t is 32 bits on both ABIs; the kernel reads the low word, so -1 stays -1.
        let ids = [
            args[0] as u32 as u64,
            args[1] as u32 as u64,
            args[2] as u32 as u64,
        ];
        let result = raw(host_nr, [ids[0], ids[1], ids[2], 0, 0, 0]);
        self.creds_refresh();
        result
    }

    /// `getresuid(2)` / `getresgid(2)` from the host's current ids.
    pub(super) fn get_res_ids(
        &mut self,
        mem: &mut impl AddressSpace,
        args: [u64; 6],
        gid: bool,
    ) -> Result<u64, i32> {
        let (uids, gids) = self.creds_refresh();
        let ids = if gid { gids } else { uids };
        for (addr, value) in args[..3].iter().zip(ids) {
            write_bytes(mem, *addr, &value.to_le_bytes())?;
        }
        Ok(0)
    }

    /// `setgroups(2)`, forwarded to the host kernel.
    pub(super) fn setgroups_host(
        &mut self,
        mem: &mut impl AddressSpace,
        size: u64,
        list: u64,
    ) -> Result<u64, i32> {
        if size > NGROUPS_MAX {
            return Err(host::EINVAL);
        }
        let groups = if size == 0 {
            Vec::new()
        } else {
            read_bytes(mem, list, size as usize * 4)?
        };
        if let Some(fake) = self.fake_creds() {
            if !fake.privileged_gid() {
                return Err(host::EPERM);
            }
            fake.groups = groups
                .chunks_exact(4)
                .map(|id| u32::from_le_bytes(id.try_into().unwrap()))
                .collect();
            return Ok(0);
        }
        let ptr = if groups.is_empty() {
            0
        } else {
            groups.as_ptr() as u64
        };
        raw(x86::SETGROUPS, [size, ptr, 0, 0, 0, 0])
    }

    /// `getgroups(2)`: the emulated groups under fake root, the host's otherwise.
    pub(super) fn getgroups_any(
        &mut self,
        mem: &mut impl AddressSpace,
        size: u64,
        list: u64,
    ) -> Result<u64, i32> {
        let Some(fake) = self.fake_creds() else {
            return self.getgroups(mem, size, list);
        };
        let groups = fake.groups.clone();
        let count = groups.len() as u64;
        if size == 0 {
            return Ok(count);
        }
        if size < count {
            return Err(host::EINVAL);
        }
        let bytes: Vec<u8> = groups.iter().flat_map(|gid| gid.to_le_bytes()).collect();
        write_bytes(mem, list, &bytes)?;
        Ok(count)
    }

    /// `capget(2)`: the emulated sets under the T0 runner, the host's otherwise.
    pub(super) fn capget_any(
        &mut self,
        mem: &mut impl AddressSpace,
        hdr: u64,
        data: u64,
    ) -> Result<u64, i32> {
        let Some(caps) = self.fake_creds().and_then(|fake| fake.caps) else {
            return self.capget(mem, hdr, data);
        };
        let header = read_bytes(mem, hdr, 8)?;
        let version = u32::from_le_bytes(header[0..4].try_into().unwrap());
        let Some(count) = Self::cap_structs(version) else {
            write_bytes(mem, hdr, &0x2008_0522u32.to_le_bytes())?;
            return if data == 0 { Ok(0) } else { Err(host::EINVAL) };
        };
        if i32::from_le_bytes(header[4..8].try_into().unwrap()) < 0 {
            return Err(host::EINVAL);
        }
        if data == 0 {
            return Ok(0);
        }
        let mut out = Vec::with_capacity(12 * count);
        for half in 0..count {
            let shift = 32 * half;
            out.extend_from_slice(&((caps.effective >> shift) as u32).to_le_bytes());
            out.extend_from_slice(&((caps.permitted >> shift) as u32).to_le_bytes());
            out.extend_from_slice(&((caps.inheritable >> shift) as u32).to_le_bytes());
        }
        write_bytes(mem, data, &out)?;
        Ok(0)
    }

    /// `capset(2)`, forwarded to the host kernel for the calling thread.
    pub(super) fn capset_host(
        &mut self,
        mem: &mut impl AddressSpace,
        hdr: u64,
        data: u64,
    ) -> Result<u64, i32> {
        let mut header = read_bytes(mem, hdr, 8)?;
        let version = u32::from_le_bytes(header[0..4].try_into().unwrap());
        let Some(count) = Self::cap_structs(version) else {
            write_bytes(mem, hdr, &0x2008_0522u32.to_le_bytes())?;
            return Err(host::EINVAL);
        };
        let pid = i32::from_le_bytes(header[4..8].try_into().unwrap());
        if pid != 0 && pid != self.process.pid as i32 && pid != self.process.tid as i32 {
            return Err(host::EPERM);
        }
        // The guest's pid is not necessarily the host's; the caller itself is pid 0.
        header[4..8].copy_from_slice(&0i32.to_le_bytes());
        let caps = read_bytes(mem, data, 12 * count)?;
        if let Some(fake) = self.fake_creds() {
            let Some(old) = fake.caps else {
                // A fake root's capability changes are bookkeeping the host never sees.
                return Ok(0);
            };
            let word = |i: usize| u32::from_le_bytes(caps[i * 4..i * 4 + 4].try_into().unwrap());
            let join = |lo: u32, hi: u32| u64::from(lo) | u64::from(hi) << 32;
            let hi = |i: usize| if count == 2 { word(3 + i) } else { 0 };
            let new = Caps {
                effective: join(word(0), hi(0)),
                permitted: join(word(1), hi(1)),
                inheritable: join(word(2), hi(2)),
            };
            // The kernel's rules (cap_capset), taking CAP_SETPCAP as held by whoever holds
            // the effective bit and ignoring the bounding set.
            let setpcap = old.effective & (1 << 8) != 0;
            if new.permitted & !old.permitted != 0
                || new.effective & !new.permitted != 0
                || (!setpcap && new.inheritable & !(old.inheritable | old.permitted) != 0)
            {
                return Err(host::EPERM);
            }
            fake.caps = Some(new);
            return Ok(0);
        }
        raw(
            x86::CAPSET,
            [header.as_mut_ptr() as u64, caps.as_ptr() as u64, 0, 0, 0, 0],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_root_clears_the_emulated_capabilities() {
        let all = Caps {
            inheritable: 0,
            permitted: u64::MAX,
            effective: u64::MAX,
        };
        let mut creds = FakeCreds {
            caps: Some(all),
            ..FakeCreds::default()
        };
        assert!(creds.privileged_uid() && creds.privileged_gid());
        // Dropping only the effective id keeps the permitted set, so root can come back.
        let old = creds.uid;
        creds
            .uid
            .set_res([-1i32 as u32, 7, -1i32 as u32], true)
            .unwrap();
        creds.adjust_caps(old);
        assert_eq!(creds.caps.unwrap().effective, 0);
        assert_eq!(creds.caps.unwrap().permitted, u64::MAX);
        let old = creds.uid;
        creds
            .uid
            .set_res([-1i32 as u32, 0, -1i32 as u32], false)
            .unwrap();
        creds.adjust_caps(old);
        assert_eq!(creds.caps.unwrap(), all);
        // Dropping every id clears both sets for good.
        let old = creds.uid;
        creds.uid.set_res([9, 9, 9], true).unwrap();
        creds.adjust_caps(old);
        assert_eq!(creds.caps.unwrap().permitted, 0);
        assert!(!creds.privileged_uid());
        // Each copy of the credentials is independent, as after a fork.
        let child = FakeCreds {
            caps: Some(all),
            ..FakeCreds::default()
        };
        assert!(child.privileged_uid());
    }

    #[test]
    fn fake_root_drops_privileges_like_the_kernel() {
        let mut uid = IdSet::default();
        // Root may switch everything.
        uid.set_res([42, 42, 42], true).unwrap();
        assert_eq!(uid.ids(), [42, 42, 42]);
        // An unprivileged process cannot regain root.
        assert_eq!(uid.set_id(0, false), Err(host::EPERM));
        assert_eq!(uid.set_res([0, KEEP, KEEP], false), Err(host::EPERM));
        // It may keep or shuffle its own ids.
        uid.set_id(42, false).unwrap();
        assert_eq!(uid.set_fs(KEEP, false), 42);
        assert_eq!(uid.set_id(KEEP, true), Err(host::EINVAL));
        // setreuid with a new real id also moves the saved id.
        let mut root = IdSet::default();
        root.set_re(7, 9, true).unwrap();
        assert_eq!(root.ids(), [7, 9, 9]);
        assert_eq!(root.fs, 9);
        // Temporary drop: effective only, saved stays root, so root can come back.
        let mut temp = IdSet::default();
        temp.set_res([KEEP, 42, KEEP], true).unwrap();
        assert_eq!(temp.ids(), [0, 42, 0]);
        temp.set_res([KEEP, 0, KEEP], false).unwrap();
        assert_eq!(temp.effective, 0);
    }
}
