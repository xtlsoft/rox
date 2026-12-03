//! Controlling terminals, sessions and foreground process groups.
//!
//! Linux makes a terminal a `controlling terminal` of at most one session (a tty has one
//! `session`), and each controlling terminal has one `foreground process group`. Only the
//! members of that group may read from the terminal, and (when `TOSTOP` is set) write to it:
//! a background member is stopped with `SIGTTIN`/`SIGTTOU` instead.
//!
//! This module holds the per-machine model. It deliberately never calls the host's
//! `TIOCSCTTY`/`TIOCSPGRP`: those would make the emulator's own process the terminal's
//! session, which is not the guest's session. A terminal is identified by the device number
//! of the host character device behind the guest descriptor (`(major << 32) | minor`, the
//! same identity `fstat` reports), and the model keeps one duplicate of the descriptor so
//! that `/dev/tty` keeps working after the guest closes its own descriptors.
//!
//! The access rules follow POSIX and the Linux `n_tty` driver:
//!
//! * a read from a background process group stops the group with `SIGTTIN`,
//! * a write from a background process group stops it with `SIGTTOU` only when `TOSTOP` is
//!   set in the terminal's `c_lflag`,
//! * if that signal is ignored or blocked, or the process group is orphaned, the call fails
//!   with `EIO` instead of stopping, and
//! * a signal whose default action is stop parks the process; `SIGCONT` resumes it.

use std::collections::BTreeMap;

use rox_mem::Memory;

use crate::host::{self, RawFd};

/// Make the terminal the caller's controlling terminal.
pub const TIOCSCTTY: i64 = 0x540E;
/// Get the terminal's foreground process group.
pub const TIOCGPGRP: i64 = 0x540F;
/// Set the terminal's foreground process group.
pub const TIOCSPGRP: i64 = 0x5410;
/// Give up the controlling terminal.
pub const TIOCNOTTY: i64 = 0x5422;

/// `TOSTOP`: signal background writers with `SIGTTOU` (a `c_lflag` bit).
pub const TOSTOP: u32 = 0o400;

/// `S_IFMT` and `S_IFCHR` from the Linux stat ABI.
const S_IFMT: u16 = 0o170000;
const S_IFCHR: u16 = 0o020000;

/// Identity of a controlling terminal: the `rdev` of the host character device.
pub type TtyId = u64;

/// The device identity of `fd` when it is a terminal, else `None`.
///
/// A character device is a terminal exactly when the host accepts a termios request on it
/// (`TCGETS`), which rejects `/dev/null`, `/dev/zero` and other character devices that are
/// not terminals without needing a device-name table.
pub fn tty_id(fd: RawFd) -> Option<TtyId> {
    let mut termios = host::Termios::default();
    if host::tcgetattr_host(fd, &mut termios).is_err() {
        return None;
    }
    let statx = host::statx_at(fd, b"", host::AT_EMPTY_PATH, host::STATX_BASIC_STATS).ok()?;
    if statx.mode & S_IFMT != S_IFCHR {
        return None;
    }
    Some((u64::from(statx.rdev_major) << 32) | u64::from(statx.rdev_minor))
}

/// Whether the guest path at `addr` is exactly `/dev/tty`.
///
/// This is used by every dispatcher's `openat` hook, so it compares at most eight bytes and
/// returns false on the first mismatch (or on a fault, which the unmodified open reports).
pub fn is_dev_tty_path(mem: &impl Memory, addr: u64) -> bool {
    const TARGET: &[u8] = b"/dev/tty";
    for (index, &expected) in TARGET.iter().enumerate() {
        let Ok(byte) = mem.read_u8(addr + index as u64) else {
            return false;
        };
        if byte != expected {
            return false;
        }
    }
    mem.read_u8(addr + TARGET.len() as u64)
        .is_ok_and(|byte| byte == 0)
}

/// Whether `TOSTOP` is set in the terminal's local mode flags.
pub fn tostop(fd: RawFd) -> bool {
    let mut termios = host::Termios::default();
    match host::tcgetattr_host(fd, &mut termios) {
        Ok(()) => termios.c_lflag & TOSTOP != 0,
        Err(_) => false,
    }
}

/// What a background-terminal access does.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TtyAccess {
    /// The caller is in the foreground process group: perform the operation.
    Foreground,
    /// Stop the caller with this signal (its default action is stop).
    Stop(i32),
    /// Fail with `EIO` because the signal is ignored/blocked or the group is orphaned.
    Eio,
}

/// Decide what a read or write of the controlling terminal does to a background caller.
///
/// `is_write` selects between `SIGTTIN` and `SIGTTOU`, and `tostop` is only consulted for a
/// write. This is Linux's `__tty_check_change`: an ignored or blocked `SIGTTIN` makes a read
/// fail with `EIO`, but an ignored or blocked `SIGTTOU` lets a `TOSTOP` write proceed (POSIX
/// says the same); otherwise an orphaned group gets `EIO` and everyone else stops. A
/// foreground caller always proceeds.
pub fn background_access(
    is_write: bool,
    tostop: bool,
    ignored_or_blocked: bool,
    orphaned: bool,
) -> TtyAccess {
    if is_write && !tostop {
        return TtyAccess::Foreground;
    }
    if ignored_or_blocked {
        return if is_write {
            TtyAccess::Foreground
        } else {
            TtyAccess::Eio
        };
    }
    if orphaned {
        return TtyAccess::Eio;
    }
    TtyAccess::Stop(if is_write {
        crate::signal::SIGTTOU
    } else {
        crate::signal::SIGTTIN
    })
}

/// Decide what a terminal-mode change (tcsetattr, TIOCSPGRP) does to a background caller.
///
/// Linux's tty_check_change treats an ignored or blocked SIGTTOU as permission to proceed,
/// checked before anything else (a shell whose own group is orphaned takes the terminal back
/// this way), then an orphaned process group as EIO; otherwise the caller is stopped by
/// SIGTTOU.
pub fn change_access(ignored_or_blocked: bool, orphaned: bool) -> TtyAccess {
    if ignored_or_blocked {
        return TtyAccess::Foreground;
    }
    if orphaned {
        return TtyAccess::Eio;
    }
    TtyAccess::Stop(crate::signal::SIGTTOU)
}

/// One controlling terminal's session and foreground process group.
#[derive(Debug)]
pub struct TtyState {
    /// Session that owns this terminal as its controlling terminal.
    pub session: u32,
    /// Process group that may use the terminal without stopping.
    pub fg_pgrp: u32,
    /// A duplicate of the terminal descriptor, kept alive for `/dev/tty`.
    pub fd: RawFd,
}

impl Drop for TtyState {
    fn drop(&mut self) {
        let _ = host::close_fd(self.fd);
    }
}

/// Every controlling terminal, keyed by device identity.
#[derive(Debug, Default)]
pub struct TtyTable {
    ttys: BTreeMap<TtyId, TtyState>,
}

impl TtyTable {
    /// The state of terminal `id`.
    pub fn get(&self, id: TtyId) -> Option<&TtyState> {
        self.ttys.get(&id)
    }

    /// The mutable state of terminal `id`.
    pub fn get_mut(&mut self, id: TtyId) -> Option<&mut TtyState> {
        self.ttys.get_mut(&id)
    }

    /// The terminal owned by `session`, if any.
    pub fn for_session(&self, session: u32) -> Option<(TtyId, &TtyState)> {
        self.ttys
            .iter()
            .find(|(_, state)| state.session == session)
            .map(|(&id, state)| (id, state))
    }

    /// Insert `state`, returning (and closing) a previous terminal with the same identity.
    pub fn insert(&mut self, id: TtyId, state: TtyState) -> Option<TtyState> {
        self.ttys.insert(id, state)
    }

    /// Remove and close terminal `id`.
    pub fn remove(&mut self, id: TtyId) -> Option<TtyState> {
        self.ttys.remove(&id)
    }

    /// Whether no terminal is currently a controlling terminal.
    pub fn is_empty(&self) -> bool {
        self.ttys.is_empty()
    }

    /// Number of controlling terminals.
    pub fn len(&self) -> usize {
        self.ttys.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_background_read_always_stops() {
        assert_eq!(
            background_access(false, false, false, false),
            TtyAccess::Stop(crate::signal::SIGTTIN)
        );
        assert_eq!(
            background_access(false, true, false, false),
            TtyAccess::Stop(crate::signal::SIGTTIN)
        );
    }

    #[test]
    fn a_background_write_stops_only_with_tostop() {
        assert_eq!(
            background_access(true, false, false, false),
            TtyAccess::Foreground
        );
        assert_eq!(
            background_access(true, true, false, false),
            TtyAccess::Stop(crate::signal::SIGTTOU)
        );
    }

    #[test]
    fn a_mode_change_proceeds_when_sigttou_is_ignored() {
        assert_eq!(change_access(true, false), TtyAccess::Foreground);
        assert_eq!(
            change_access(false, false),
            TtyAccess::Stop(crate::signal::SIGTTOU)
        );
        assert_eq!(change_access(false, true), TtyAccess::Eio);
        assert_eq!(change_access(true, true), TtyAccess::Foreground);
    }

    #[test]
    fn ignored_blocked_and_orphaned_groups_get_eio() {
        assert_eq!(background_access(false, false, true, false), TtyAccess::Eio);
        assert_eq!(background_access(false, false, false, true), TtyAccess::Eio);
        assert_eq!(background_access(true, true, false, true), TtyAccess::Eio);
    }

    #[test]
    fn an_ignored_or_blocked_sigttou_lets_a_tostop_write_proceed() {
        assert_eq!(
            background_access(true, true, true, false),
            TtyAccess::Foreground
        );
        assert_eq!(
            background_access(true, true, true, true),
            TtyAccess::Foreground
        );
    }
}
