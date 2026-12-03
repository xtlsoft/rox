//! Socket control messages and the small piece of AF_UNIX state the host cannot carry.
//!
//! The syscall layer runs every socket on a real host socket, so queueing, epoll readiness and
//! the protocol implementation are the kernel's. Two pieces of the guest ABI are not visible on
//! the host side, though:
//!
//! * SCM_RIGHTS carries *guest* descriptor numbers. The syscall layer translates them to host
//!   descriptors before sendmsg(2) and back after recvmsg(2); this module only implements the
//!   ancillary-message wire format.
//! * SCM_CREDENTIALS and SO_PEERCRED carry the *guest* process identity. The host can only
//!   report the emulator's own pid, and a guest child's pid exists only inside the emulator.
//!   Credential delivery is therefore emulated in SocketTable: every socket is keyed by the
//!   host socket inode (which every dup(2) shares), connected peers know each other, and a
//!   sender queues the credentials the receiver asked for with SO_PASSCRED.
//!
//! The table is deliberately permissive about stale keys: an inode is never reused while any
//! descriptor for it is open, and a closed socket's entry is small and forgotten with the run.

use std::collections::{BTreeMap, VecDeque};

use crate::host;
use crate::vfs::Object;

/// SCM_RIGHTS: transfer descriptors.
pub const SCM_RIGHTS: i32 = 1;
/// SCM_CREDENTIALS: transfer a struct ucred.
pub const SCM_CREDENTIALS: i32 = 2;
/// SOL_SOCKET, the level of both of the control messages above.
pub const SOL_SOCKET: i32 = 1;
/// SO_PASSCRED: request credential ancillary data on receive.
pub const SO_PASSCRED: i32 = 16;
/// SO_PEERCRED: credentials of the peer at connect time.
pub const SO_PEERCRED: i32 = 17;

/// struct cmsghdr on a 64-bit Linux ABI: a length, a level, a type and 8-byte alignment.
pub const CMSG_HEADER: usize = 16;
/// Kernel limit on descriptors in one SCM_RIGHTS control message (SCM_MAX_FD).
pub const SCM_MAX_FD: usize = 253;

/// struct ucred, the SCM_CREDENTIALS and SO_PEERCRED payload.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Ucred {
    /// Guest pid.
    pub pid: i32,
    /// Real user id.
    pub uid: u32,
    /// Real group id.
    pub gid: u32,
}

impl Ucred {
    /// The 12-byte kernel layout: three native-endian 32-bit fields.
    pub fn to_bytes(self) -> [u8; 12] {
        let mut out = [0u8; 12];
        out[0..4].copy_from_slice(&self.pid.to_ne_bytes());
        out[4..8].copy_from_slice(&self.uid.to_ne_bytes());
        out[8..12].copy_from_slice(&self.gid.to_ne_bytes());
        out
    }

    /// Parse a 12-byte struct ucred.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != 12 {
            return None;
        }
        Some(Ucred {
            pid: i32::from_ne_bytes(bytes[0..4].try_into().ok()?),
            uid: u32::from_ne_bytes(bytes[4..8].try_into().ok()?),
            gid: u32::from_ne_bytes(bytes[8..12].try_into().ok()?),
        })
    }
}

/// One ancillary message, independent of the layout it was read from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cmsg {
    /// cmsg_level.
    pub level: i32,
    /// cmsg_type.
    pub kind: i32,
    /// Payload bytes, without the header and without the padding.
    pub data: Vec<u8>,
}

impl Cmsg {
    /// A message with a payload.
    pub fn new(level: i32, kind: i32, data: Vec<u8>) -> Self {
        Cmsg { level, kind, data }
    }

    /// The aligned on-wire length of this message.
    pub fn wire_len(&self) -> usize {
        align(CMSG_HEADER + self.data.len())
    }

    /// Append this message, header, payload and padding, to out.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        let len = CMSG_HEADER + self.data.len();
        out.extend_from_slice(&(len as u64).to_ne_bytes());
        out.extend_from_slice(&self.level.to_ne_bytes());
        out.extend_from_slice(&self.kind.to_ne_bytes());
        out.extend_from_slice(&self.data);
        out.resize(out.len() + (align(len) - len), 0);
    }
}

/// Round a control-message length up to the kernel's 8-byte alignment.
pub const fn align(len: usize) -> usize {
    (len + 7) & !7
}

/// Parse an ancillary-message buffer.
///
/// The kernel rejects a message whose length is shorter than the header or longer than the
/// remaining buffer; EINVAL is reported for both, matching sendmsg(2). A trailing fragment
/// shorter than a header is padding and is ignored, again as the kernel's CMSG_NXTHDR does.
pub fn parse_control(buf: &[u8]) -> Result<Vec<Cmsg>, i32> {
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < buf.len() {
        if buf.len() - offset < CMSG_HEADER {
            break;
        }
        let len = u64::from_ne_bytes(buf[offset..offset + 8].try_into().unwrap()) as usize;
        if len < CMSG_HEADER {
            return Err(host::EINVAL);
        }
        if len > buf.len() - offset {
            return Err(host::EINVAL);
        }
        let level = i32::from_ne_bytes(buf[offset + 8..offset + 12].try_into().unwrap());
        let kind = i32::from_ne_bytes(buf[offset + 12..offset + 16].try_into().unwrap());
        let data = buf[offset + CMSG_HEADER..offset + len].to_vec();
        out.push(Cmsg { level, kind, data });
        let step = align(len);
        if step == 0 {
            break;
        }
        offset += step;
    }
    Ok(out)
}

/// Serialise ancillary messages; used for both the host call and the guest reply.
pub fn encode_control(cmsgs: &[Cmsg]) -> Vec<u8> {
    let mut out = Vec::new();
    for cmsg in cmsgs {
        cmsg.encode_into(&mut out);
    }
    out
}

/// A stable key for a guest AF_UNIX address, used to find the socket that bound it.
///
/// The family is kept and the path is cut at its NUL terminator, so the zero padding a
/// translated sockaddr carries does not affect the match. Abstract names have no terminator
/// and may contain NUL bytes, so they are kept verbatim.
pub fn addr_key(raw: &[u8]) -> Vec<u8> {
    if raw.len() < 3 {
        return raw.to_vec();
    }
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&raw[..2]);
    if raw[2] == 0 {
        out.extend_from_slice(&raw[3..]);
        return out;
    }
    let end = raw[2..]
        .iter()
        .position(|&byte| byte == 0)
        .map_or(raw.len(), |index| index + 2);
    out.extend_from_slice(&raw[2..end]);
    out
}

/// Per-socket emulated state, keyed by host socket inode.
#[derive(Clone, Debug, Default)]
pub struct SocketMeta {
    /// The connected peer's inode, for a socketpair or a completed connect(2).
    pub peer: Option<u64>,
    /// Whether the guest enabled SO_PASSCRED on this socket.
    pub passcred: bool,
    /// Credentials queued for messages this socket will receive.
    pub inbox: VecDeque<Ucred>,
    /// Credentials for a connection that has not been accepted yet.
    ///
    /// A client can send before the server calls accept(2); the accepted socket does not exist
    /// yet, so the credentials wait on the client and move to the accepted socket at accept time.
    pub handoff: VecDeque<Ucred>,
    /// Credentials of the process that created or accepted this socket.
    pub owner: Ucred,
    /// Whether listen(2) was called.
    pub listening: bool,
    /// Client inodes that connected to this listening socket, in connect(2) order.
    pub backlog: VecDeque<u64>,
}

/// The emulated AF_UNIX state shared by every guest process in one run.
#[derive(Clone, Debug, Default)]
pub struct SocketTable {
    sockets: BTreeMap<u64, SocketMeta>,
    by_addr: BTreeMap<Vec<u8>, u64>,
    /// Virtual objects carried through SCM_RIGHTS, keyed by a transfer token.
    ///
    /// A virtual descriptor (epoll, signalfd, pidfd or a procfs file) has no host object the
    /// kernel could pass to the peer, so the syscall layer sends a carrier memfd instead. The
    /// carrier's first eight bytes hold this token; the object itself lives here, in the table
    /// every guest process of the run shares. Receiving the carrier looks the token up and
    /// installs a fresh descriptor for the object.
    virtuals: BTreeMap<u64, (u64, Object)>,
    /// Carrier inode to transfer token, used to recognise a virtual carrier on receive.
    carriers: BTreeMap<u64, u64>,
    /// Next token to hand out; tokens are never reused, so a stale carrier can never resolve to
    /// an unrelated object.
    next_virtual: u64,
}

/// Largest number of in-flight virtual transfers one run keeps.
///
/// A carrier that is queued on a socket and never received can only be reclaimed by the kernel
/// when the socket is closed, which this table cannot observe. The bound keeps a guest that
/// leaks transfers from growing the table without limit; the oldest transfer is forgotten and a
/// later receive falls back to installing the carrier itself.
const MAX_VIRTUAL_TRANSFERS: usize = 4096;

impl SocketTable {
    /// The state for one socket, creating an empty entry on first use.
    pub fn entry(&mut self, key: u64) -> &mut SocketMeta {
        self.sockets.entry(key).or_default()
    }

    /// Record who owns a socket (the process that created, bound or accepted it).
    pub fn set_owner(&mut self, key: u64, owner: Ucred) {
        self.entry(key).owner = owner;
    }

    /// Record that two sockets are connected to each other.
    pub fn pair(&mut self, a: u64, b: u64) {
        self.entry(a).peer = Some(b);
        self.entry(b).peer = Some(a);
    }

    /// Remember the AF_UNIX address a socket is bound to.
    pub fn bind_addr(&mut self, key: u64, address: Vec<u8>) {
        self.by_addr.insert(address, key);
    }

    /// The socket bound to an AF_UNIX address, if this run bound one.
    pub fn lookup_addr(&self, address: &[u8]) -> Option<u64> {
        self.by_addr.get(address).copied()
    }

    /// The peer of a connected socket.
    pub fn peer(&self, key: u64) -> Option<u64> {
        self.sockets.get(&key).and_then(|meta| meta.peer)
    }

    /// The owner credentials of a socket.
    pub fn owner(&self, key: u64) -> Option<Ucred> {
        self.sockets.get(&key).map(|meta| meta.owner)
    }

    /// Whether a socket asked for SCM_CREDENTIALS on receive.
    pub fn passcred(&self, key: u64) -> bool {
        self.sockets.get(&key).is_some_and(|meta| meta.passcred)
    }

    /// Enable or disable credential delivery for a socket.
    pub fn set_passcred(&mut self, key: u64, enabled: bool) {
        self.entry(key).passcred = enabled;
    }

    /// Mark a socket as listening, or clear the mark when the guest stops listening.
    pub fn set_listening(&mut self, key: u64, listening: bool) {
        self.entry(key).listening = listening;
        if !listening {
            self.entry(key).backlog.clear();
        }
    }

    /// Whether a socket is listening.
    pub fn is_listening(&self, key: u64) -> bool {
        self.sockets.get(&key).is_some_and(|meta| meta.listening)
    }

    /// Queue one credential record for the socket that will eventually read the message.
    ///
    /// A client may send before the server accepts, so credentials for a connection to a
    /// listening socket wait on the sender until the accepted socket exists.
    pub fn queue_creds(&mut self, sender: u64, receiver: u64, cred: Ucred) {
        if self.is_listening(receiver) {
            let handoff = &mut self.entry(sender).handoff;
            // Keep the handoff queue bounded: a peer that never accepts cannot grow it without
            // bound. The kernel's own socket buffer is the natural bound.
            if handoff.len() < 1024 {
                handoff.push_back(cred);
            }
        } else if self.passcred(receiver) {
            let inbox = &mut self.entry(receiver).inbox;
            if inbox.len() < 1024 {
                inbox.push_back(cred);
            }
        }
    }

    /// Deliver a credential record to the receiver of one message.
    pub fn take_creds(&mut self, key: u64) -> Option<Ucred> {
        self.sockets.get_mut(&key)?.inbox.pop_front()
    }

    /// Record a client connection on a listening socket.
    pub fn push_backlog(&mut self, listener: u64, client: u64) {
        let backlog = &mut self.entry(listener).backlog;
        if backlog.len() < 4096 {
            backlog.push_back(client);
        }
    }

    /// Pair a freshly accepted socket with the next client that connected.
    ///
    /// Credentials the client queued while the connection was pending move to the accepted
    /// socket, which is the socket the server will actually read from.
    pub fn accept_pair(&mut self, listener: u64, accepted: u64) -> Option<u64> {
        let client = self.sockets.get_mut(&listener)?.backlog.pop_front()?;
        self.pair(accepted, client);
        let handoff = self
            .sockets
            .get_mut(&client)
            .map(|meta| std::mem::take(&mut meta.handoff))
            .unwrap_or_default();
        {
            let inbox = &mut self.entry(accepted).inbox;
            for cred in handoff {
                if inbox.len() >= 1024 {
                    break;
                }
                inbox.push_back(cred);
            }
        }
        Some(client)
    }

    /// Register one virtual object behind a carrier inode and return its transfer token.
    pub fn register_virtual(&mut self, carrier_inode: u64, object: Object) -> u64 {
        if self.virtuals.len() >= MAX_VIRTUAL_TRANSFERS
            && let Some((&oldest, _)) = self.virtuals.iter().next()
            && let Some((old_inode, _)) = self.virtuals.remove(&oldest)
        {
            self.carriers.remove(&old_inode);
        }
        let token = self.next_virtual.max(1);
        self.next_virtual = token.wrapping_add(1).max(1);
        self.carriers.insert(carrier_inode, token);
        self.virtuals.insert(token, (carrier_inode, object));
        token
    }

    /// The transfer token a received carrier names, if it is one of this run's carriers.
    pub fn carrier_token(&self, carrier_inode: u64) -> Option<u64> {
        self.carriers.get(&carrier_inode).copied()
    }

    /// The object behind a transfer token.
    pub fn virtual_object(&self, token: u64) -> Option<&Object> {
        self.virtuals.get(&token).map(|(_, object)| object)
    }

    /// Forget a transfer whose carrier could not be prepared.
    pub fn forget_virtual(&mut self, token: u64) {
        if let Some((inode, _)) = self.virtuals.remove(&token) {
            self.carriers.remove(&inode);
        }
    }

    /// The credentials at the head of a socket's inbox without consuming them.
    ///
    /// MSG_PEEK receives the same ancillary data again, so the queued credential has to stay
    /// in place until a non-peeking receive consumes the message.
    pub fn peek_creds(&self, key: u64) -> Option<Ucred> {
        self.sockets.get(&key)?.inbox.front().copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_messages_round_trip_with_alignment() {
        let cmsgs = vec![
            Cmsg::new(SOL_SOCKET, SCM_RIGHTS, 7i32.to_ne_bytes().to_vec()),
            Cmsg::new(SOL_SOCKET, SCM_CREDENTIALS, (1i32).to_ne_bytes().to_vec()),
        ];
        let bytes = encode_control(&cmsgs);
        assert_eq!(bytes.len(), align(20) + align(20));
        assert_eq!(parse_control(&bytes).unwrap(), cmsgs);
        // A control message whose header claims more bytes than remain is rejected, exactly as
        // the kernel rejects CMSG_OK failures.
        assert_eq!(parse_control(&bytes[..bytes.len() - 8]), Err(host::EINVAL));
        // Trailing padding shorter than a header is ignored.
        assert_eq!(parse_control(&bytes).unwrap().len(), 2);
    }

    #[test]
    fn credentials_use_the_guest_process_identity() {
        let cred = Ucred {
            pid: 4321,
            uid: 7,
            gid: 9,
        };
        assert_eq!(Ucred::from_bytes(&cred.to_bytes()), Some(cred));
        assert_eq!(Ucred::from_bytes(&[0u8; 8]), None);
    }

    #[test]
    fn abstract_and_path_addresses_have_stable_keys() {
        let mut path = vec![1, 0, b'/', b't', b'm', b'p', b'/', b's'];
        path.extend_from_slice(&[0u8; 100]);
        let mut same = vec![1, 0, b'/', b't', b'm', b'p', b'/', b's', 0];
        same.push(0);
        assert_eq!(addr_key(&path), addr_key(&same));
        let anonymous = vec![1u8, 0, 0, b'n', 0, b'a'];
        // The leading NUL is the abstract-namespace marker; the name itself is kept verbatim.
        assert_eq!(addr_key(&anonymous), vec![1u8, 0, b'n', 0, b'a']);
        // An abstract name's trailing NULs are part of the name, not padding.
        let mut padded = anonymous.clone();
        padded.extend_from_slice(&[0u8; 4]);
        assert_ne!(addr_key(&anonymous), addr_key(&padded));
        assert_ne!(addr_key(&anonymous), addr_key(&path));
    }

    #[test]
    fn virtual_transfers_are_keyed_by_an_unreused_token() {
        let mut table = SocketTable::default();
        let token = table.register_virtual(42, Object::Signalfd(crate::vfs::Signalfd::new(0x10)));
        assert_eq!(table.carrier_token(42), Some(token));
        assert!(matches!(
            table.virtual_object(token),
            Some(Object::Signalfd(signalfd)) if signalfd.mask == 0x10
        ));
        assert_eq!(table.carrier_token(43), None);
        assert!(table.virtual_object(token + 1).is_none());
        // A second transfer gets a fresh token even for the same inode.
        let second = table.register_virtual(42, Object::Signalfd(crate::vfs::Signalfd::new(0x20)));
        assert_ne!(token, second);
        assert_eq!(table.carrier_token(42), Some(second));
    }

    #[test]
    fn peeking_credentials_does_not_consume_the_message() {
        let mut table = SocketTable::default();
        let cred = Ucred {
            pid: 7,
            uid: 8,
            gid: 9,
        };
        table.set_passcred(3, true);
        table.queue_creds(4, 3, cred);
        assert_eq!(table.peek_creds(3), Some(cred));
        assert_eq!(table.peek_creds(3), Some(cred));
        assert_eq!(table.take_creds(3), Some(cred));
        assert_eq!(table.peek_creds(3), None);
    }
}
