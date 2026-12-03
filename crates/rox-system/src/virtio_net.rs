//! virtio-net queue processing and a host user-mode network backend.
//!
//! The transport registers live in [rox_devices::VirtioMmio]; this module owns everything
//! that needs guest memory or a host socket: the split-virtqueue RX/TX rings, the virtio-net
//! packet header, ARP/IPv4/UDP/TCP framing, and a NAT-style backend that turns guest frames
//! into host loopback traffic. There are no raw sockets and no host network configuration
//! changes: the backend has one UDP socket bound to \`127.0.0.1:0\`, optional TCP listeners on
//! \`127.0.0.1\`, and synthesises the gateway MAC/IP (\`10.0.2.2\`) for the guest.
//!
//! # Address mapping
//!
//! The guest is configured (by its own stack) with an address such as \`10.0.2.15/24\` and a
//! default gateway of \`10.0.2.2\`. When it sends a UDP datagram to \`10.0.2.2:<port>\`, the
//! backend forwards the payload to \`127.0.0.1:<port>\` and remembers
//! \`(guest address, guest port, host port)\` so a reply from that host port is framed back to
//! the guest. TCP works the same way: a guest SYN to \`10.0.2.2:<port>\` opens a host
//! \`TcpStream\` to \`127.0.0.1:<port>\` and the backend proxies the byte stream with a small
//! TCP state machine (SYN/SYN-ACK/ACK, data, FIN, RST). A host client that connects to a
//! listener registered with [HostNetwork::listen] becomes a connection *to the guest*: the
//! backend sends a SYN to \`10.0.2.15:<listening port>\` and proxies the accepted stream.
//!
//! The backend is non-blocking. [HostNetwork::poll] drains host input, and
//! [VirtioNetQueue::process] moves frames between the backend and the guest rings. The
//! cooperative execution loop calls it from the machine poll point; the host-thread backend
//! calls it from its dedicated device thread. Neither path takes a lock while a host socket
//! call is in progress, so a slow or absent peer cannot stall the vCPUs.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{Ipv4Addr, SocketAddrV4, TcpListener, TcpStream, UdpSocket};
use std::time::Duration;

use rox_devices::{NET_FRAME_MAX, VIRTIO_NET_HDR_LEN, VirtioQueueState};

use crate::memmap;
use crate::memory::SystemMemory;

/// Ethernet header length.
const ETH_HDR_LEN: usize = 14;
/// Ethertype: ARP.
const ETHERTYPE_ARP: u16 = 0x0806;
/// Ethertype: IPv4.
const ETHERTYPE_IPV4: u16 = 0x0800;
/// IP protocol: ICMP.
const IPPROTO_ICMP: u8 = 1;
/// IP protocol: TCP.
const IPPROTO_TCP: u8 = 6;
/// IP protocol: UDP.
const IPPROTO_UDP: u8 = 17;

/// TCP control bits.
const TCP_FIN: u8 = 0x01;
const TCP_SYN: u8 = 0x02;
const TCP_RST: u8 = 0x04;
const TCP_PSH: u8 = 0x08;
const TCP_ACK: u8 = 0x10;
/// Advertised TCP receive window.
const TCP_WINDOW: u16 = 65535;

/// Maximum number of frames buffered for the guest before new ones are dropped.
const MAX_PENDING_FRAMES: usize = 256;
/// Maximum number of remembered UDP NAT mappings.
const MAX_UDP_FLOWS: usize = 256;
/// Maximum number of simultaneous TCP proxy connections.
const MAX_TCP_FLOWS: usize = 64;
/// Maximum host bytes moved per poll call, bounding the time spent in the device thread.
const MAX_HOST_BYTES: usize = 64 * 1024;
/// Largest UDP datagram accepted from the host.
const MAX_UDP_DATAGRAM: usize = 2048;

/// Address configuration of the user-mode network.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetConfig {
    /// MAC address advertised in the virtio config space and used as the Ethernet source.
    pub mac: [u8; 6],
    /// MAC address of the synthetic gateway.
    pub host_mac: [u8; 6],
    /// Gateway address the guest sends off-link traffic to.
    pub gateway: Ipv4Addr,
    /// Address the backend uses as the guest's own address when it initiates a connection
    /// to a host-side listener.
    pub guest_ip: Ipv4Addr,
}

impl Default for NetConfig {
    fn default() -> Self {
        NetConfig {
            mac: memmap::VIRTIO_NET_MAC,
            host_mac: memmap::VIRTIO_NET_GATEWAY_MAC,
            gateway: Ipv4Addr::new(10, 0, 2, 2),
            guest_ip: Ipv4Addr::new(10, 0, 2, 15),
        }
    }
}

/// Counters for diagnostics and throughput measurements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetStats {
    /// Frames accepted from the guest.
    pub tx_frames: u64,
    /// Frames delivered to the guest.
    pub rx_frames: u64,
    /// Bytes of guest frame payload accepted.
    pub tx_bytes: u64,
    /// Bytes of guest frame payload delivered.
    pub rx_bytes: u64,
    /// Frames dropped because no ring buffer or mapping was available.
    pub dropped: u64,
    /// Host UDP datagrams forwarded to the guest.
    pub udp_datagrams: u64,
    /// Guest TCP connections opened to a host endpoint.
    pub tcp_connect: u64,
    /// Host TCP connections accepted into the guest.
    pub tcp_listen: u64,
}

/// A stateless NAT mapping for one guest UDP conversation.
#[derive(Clone, Copy, Debug)]
struct UdpFlow {
    guest_ip: [u8; 4],
    guest_port: u16,
    host_port: u16,
}

/// State of a proxied TCP connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TcpState {
    /// Host-initiated: SYN sent to the guest, waiting for SYN-ACK.
    SynSent,
    /// Guest-initiated: SYN-ACK sent to the guest, waiting for the final ACK.
    SynAckSent,
    /// Both sides are open.
    Established,
    /// Our FIN has been sent; waiting for the guest to close.
    Closing,
    /// The connection is finished and can be retired.
    Closed,
}

/// One proxied TCP byte stream.
struct TcpFlow {
    stream: TcpStream,
    state: TcpState,
    guest_ip: [u8; 4],
    /// The guest's TCP port (source for guest-initiated, destination for host-initiated).
    guest_port: u16,
    /// The host/gateway TCP port.
    host_port: u16,
    /// Next sequence number the guest will send.
    guest_seq: u32,
    /// Next sequence number we will send.
    our_seq: u32,
    /// The guest sent FIN.
    guest_fin: bool,
    /// The host endpoint sent EOF.
    host_eof: bool,
    /// Retire after this poll.
    dead: bool,
}

impl TcpFlow {
    fn new(
        stream: TcpStream,
        guest_ip: [u8; 4],
        guest_port: u16,
        host_port: u16,
        our_seq: u32,
    ) -> Self {
        TcpFlow {
            stream,
            state: TcpState::SynAckSent,
            guest_ip,
            guest_port,
            host_port,
            guest_seq: 0,
            our_seq,
            guest_fin: false,
            host_eof: false,
            dead: false,
        }
    }

    /// Build one TCP segment from the gateway to the guest.
    fn segment(
        &self,
        host_mac: [u8; 6],
        guest_mac: [u8; 6],
        gateway: Ipv4Addr,
        seq: u32,
        flags: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        tcp_frame(
            host_mac,
            guest_mac,
            gateway.octets(),
            self.guest_ip,
            self.host_port,
            self.guest_port,
            seq,
            if flags & TCP_ACK != 0 {
                self.guest_seq
            } else {
                0
            },
            flags,
            payload,
            self.next_ip_id(),
        )
    }

    fn next_ip_id(&self) -> u16 {
        (self.our_seq >> 8) as u16
    }
}

/// One host-side TCP listener bridged to a guest listening port.
struct Listener {
    listener: TcpListener,
    guest_port: u16,
}

impl core::fmt::Debug for Listener {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Listener")
            .field("guest_port", &self.guest_port)
            .finish_non_exhaustive()
    }
}

/// A host user-mode network backend for one virtio-net device.
pub struct HostNetwork {
    config: NetConfig,
    udp: UdpSocket,
    udp_flows: Vec<UdpFlow>,
    tcp_flows: Vec<TcpFlow>,
    listeners: Vec<Listener>,
    rx: VecDeque<Vec<u8>>,
    stats: NetStats,
    next_seq: u32,
    next_ip_id: u16,
}

impl core::fmt::Debug for HostNetwork {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("HostNetwork")
            .field("config", &self.config)
            .field("udp_flows", &self.udp_flows.len())
            .field("tcp_flows", &self.tcp_flows.len())
            .field("listeners", &self.listeners.len())
            .field("pending_rx", &self.rx.len())
            .field("stats", &self.stats)
            .finish()
    }
}

impl HostNetwork {
    /// Create a backend with one non-blocking loopback UDP socket.
    pub fn new(config: NetConfig) -> io::Result<Self> {
        let udp = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0))?;
        udp.set_nonblocking(true)?;
        Ok(HostNetwork {
            config,
            udp,
            udp_flows: Vec::new(),
            tcp_flows: Vec::new(),
            listeners: Vec::new(),
            rx: VecDeque::new(),
            stats: NetStats::default(),
            next_seq: 0x3000_0000,
            next_ip_id: 1,
        })
    }

    /// The configured addresses.
    pub const fn config(&self) -> NetConfig {
        self.config
    }

    /// The current counters.
    pub const fn stats(&self) -> NetStats {
        self.stats
    }

    /// Number of frames waiting for an RX ring buffer.
    pub fn pending_rx(&self) -> usize {
        self.rx.len()
    }

    /// Bind a host loopback TCP listener that bridges to a guest listening port.
    ///
    /// A host client connecting to the returned port makes the backend send a SYN to
    /// \`guest_ip:<port>\`; the guest accepts it and the byte streams are proxied. A
    /// \`guest_port\` of zero asks the host for an ephemeral port, which is returned and must
    /// then be used as the guest's listening port.
    pub fn listen(&mut self, guest_port: u16) -> io::Result<u16> {
        let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, guest_port))?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        self.listeners.push(Listener {
            listener,
            guest_port: port,
        });
        Ok(port)
    }

    /// Like [`HostNetwork::listen`], but the host port and the guest port differ: a host
    /// client connecting to `127.0.0.1:host_port` reaches the guest's `guest_port`.
    /// `host_port == 0` binds a free port. Returns the bound host port.
    pub fn listen_forward(&mut self, host_port: u16, guest_port: u16) -> io::Result<u16> {
        let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, host_port))?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        self.listeners.push(Listener {
            listener,
            guest_port,
        });
        Ok(port)
    }

    /// Drop every flow and queued frame, keeping the host sockets and listeners.
    ///
    /// Called on a machine boot/reset: a guest that reboots must not inherit sequence numbers
    /// or half-open connections from its previous life.
    pub fn reset(&mut self) {
        self.udp_flows.clear();
        self.tcp_flows.clear();
        self.rx.clear();
        self.stats = NetStats::default();
        self.next_seq = 0x3000_0000;
        self.next_ip_id = 1;
    }

    /// Drain host input and advance every proxied TCP stream.
    ///
    /// This performs at most one bounded batch of non-blocking socket operations, so it can
    /// be called from the cooperative device poll point or from the host-thread device
    /// thread without risking a stall.
    pub fn poll(&mut self) {
        self.poll_udp();
        self.poll_tcp();
        self.poll_listeners();
        self.tcp_flows.retain(|flow| !flow.dead);
    }

    /// Queue one frame for the guest.
    fn push_rx(&mut self, frame: Vec<u8>) {
        if frame.len() > NET_FRAME_MAX {
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
            return;
        }
        if self.rx.len() >= MAX_PENDING_FRAMES {
            self.rx.pop_front();
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
        }
        self.stats.rx_frames = self.stats.rx_frames.wrapping_add(1);
        self.stats.rx_bytes = self
            .stats
            .rx_bytes
            .wrapping_add(frame.len().saturating_sub(ETH_HDR_LEN) as u64);
        self.rx.push_back(frame);
    }

    /// Take the next frame for the guest, if any.
    pub(crate) fn receive(&mut self) -> Option<Vec<u8>> {
        self.rx.pop_front()
    }

    /// Give a frame back after the guest ring turned out to be too small.
    fn unread(&mut self, frame: Vec<u8>) {
        if self.rx.len() < MAX_PENDING_FRAMES {
            self.rx.push_front(frame);
        }
    }

    fn poll_udp(&mut self) {
        let mut buffer = [0u8; MAX_UDP_DATAGRAM];
        for _ in 0..64 {
            match self.udp.recv_from(&mut buffer) {
                Ok((len, source)) => {
                    let host_port = source.port();
                    let Some(flow) = self
                        .udp_flows
                        .iter()
                        .rev()
                        .find(|flow| flow.host_port == host_port)
                        .copied()
                    else {
                        self.stats.dropped = self.stats.dropped.wrapping_add(1);
                        continue;
                    };
                    let frame = udp_frame(
                        self.config.host_mac,
                        self.config.mac,
                        self.config.gateway.octets(),
                        flow.guest_ip,
                        host_port,
                        flow.guest_port,
                        &buffer[..len],
                        self.next_ip_id,
                    );
                    self.next_ip_id = self.next_ip_id.wrapping_add(1);
                    self.stats.udp_datagrams = self.stats.udp_datagrams.wrapping_add(1);
                    self.push_rx(frame);
                }
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }

    fn poll_tcp(&mut self) {
        let host_mac = self.config.host_mac;
        let guest_mac = self.config.mac;
        let gateway = self.config.gateway;
        let mut moved = 0usize;
        for index in 0..self.tcp_flows.len() {
            let mut frames: Vec<Vec<u8>> = Vec::new();
            let mut eof = false;
            {
                let flow = &mut self.tcp_flows[index];
                if flow.dead
                    || flow.state == TcpState::SynSent
                    || flow.state == TcpState::SynAckSent
                {
                    continue;
                }
                let mut buffer = [0u8; 1400];
                while moved < MAX_HOST_BYTES {
                    match flow.stream.read(&mut buffer) {
                        Ok(0) => {
                            eof = true;
                            break;
                        }
                        Ok(len) => {
                            moved += len;
                            let seq = flow.our_seq;
                            flow.our_seq = flow.our_seq.wrapping_add(len as u32);
                            frames.push(flow.segment(
                                host_mac,
                                guest_mac,
                                gateway,
                                seq,
                                TCP_PSH | TCP_ACK,
                                &buffer[..len],
                            ));
                        }
                        Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                        Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                        Err(_) => {
                            eof = true;
                            break;
                        }
                    }
                }
            }
            for frame in frames {
                self.push_rx(frame);
            }
            if eof {
                let flow = &mut self.tcp_flows[index];
                flow.host_eof = true;
                if !flow.guest_fin {
                    let seq = flow.our_seq;
                    flow.our_seq = flow.our_seq.wrapping_add(1);
                    let frame =
                        flow.segment(host_mac, guest_mac, gateway, seq, TCP_FIN | TCP_ACK, &[]);
                    flow.state = TcpState::Closing;
                    self.push_rx(frame);
                } else {
                    flow.state = TcpState::Closed;
                    flow.dead = true;
                }
            }
            if moved >= MAX_HOST_BYTES {
                break;
            }
        }
    }

    fn poll_listeners(&mut self) {
        let mut accepted = Vec::new();
        for listener in &self.listeners {
            for _ in 0..8 {
                match listener.listener.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(true);
                        let _ = stream.set_nodelay(true);
                        accepted.push((stream, listener.guest_port));
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        }
        for (stream, guest_port) in accepted {
            if self.tcp_flows.len() >= MAX_TCP_FLOWS {
                self.stats.dropped = self.stats.dropped.wrapping_add(1);
                continue;
            }
            let our_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(0x1_0000);
            let mut flow = TcpFlow::new(
                stream,
                self.config.guest_ip.octets(),
                guest_port,
                guest_port,
                our_seq.wrapping_add(1),
            );
            flow.state = TcpState::SynSent;
            // SYN consumes one sequence number; guest_seq is filled in by SYN-ACK.
            let frame = flow.segment(
                self.config.host_mac,
                self.config.mac,
                self.config.gateway,
                our_seq,
                TCP_SYN,
                &[],
            );
            self.stats.tcp_listen = self.stats.tcp_listen.wrapping_add(1);
            self.push_rx(frame);
            self.tcp_flows.push(flow);
        }
    }

    /// Handle one Ethernet frame from the guest.
    pub(crate) fn transmit(&mut self, frame: &[u8]) {
        if frame.len() < ETH_HDR_LEN {
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
            return;
        }
        self.stats.tx_frames = self.stats.tx_frames.wrapping_add(1);
        self.stats.tx_bytes = self
            .stats
            .tx_bytes
            .wrapping_add(frame.len().saturating_sub(ETH_HDR_LEN) as u64);
        let ethertype = u16::from_be_bytes([frame[12], frame[13]]);
        if std::env::var_os("ROX_NET_FRAME_TRACE").is_some() {
            eprintln!(
                "NET tx len={} dst={:02x?} src={:02x?} ethertype={ethertype:#06x} first={:02x?}",
                frame.len(),
                &frame[0..6],
                &frame[6..12],
                &frame[..16]
            );
        }
        let payload = &frame[ETH_HDR_LEN..];
        match ethertype {
            ETHERTYPE_ARP => self.handle_arp(payload),
            ETHERTYPE_IPV4 => self.handle_ipv4(payload),
            _ => self.stats.dropped = self.stats.dropped.wrapping_add(1),
        }
    }

    fn handle_arp(&mut self, packet: &[u8]) {
        // htype(2) ptype(2) hlen(1) plen(1) oper(2) sha(6) spa(4) tha(6) tpa(4)
        if packet.len() < 28 {
            return;
        }
        let oper = u16::from_be_bytes([packet[6], packet[7]]);
        let target = Ipv4Addr::new(packet[24], packet[25], packet[26], packet[27]);
        if std::env::var_os("ROX_NET_FRAME_TRACE").is_some() {
            eprintln!("ARP oper={oper} target={target} packet={packet:02x?}");
        }
        if oper != 1 {
            return;
        }
        if target != self.config.gateway {
            return;
        }
        let sender_mac = &packet[8..14];
        let sender_ip = &packet[14..18];
        let mut reply = Vec::with_capacity(42);
        reply.extend_from_slice(sender_mac);
        reply.extend_from_slice(&self.config.host_mac);
        reply.extend_from_slice(&ETHERTYPE_ARP.to_be_bytes());
        reply.extend_from_slice(&[0, 1, 8, 0, 6, 4, 0, 2]);
        reply.extend_from_slice(&self.config.host_mac);
        reply.extend_from_slice(&self.config.gateway.octets());
        reply.extend_from_slice(sender_mac);
        reply.extend_from_slice(sender_ip);
        self.push_rx(reply);
    }

    fn handle_ipv4(&mut self, packet: &[u8]) {
        if packet.len() < 20 {
            return;
        }
        let version = packet[0] >> 4;
        let header_len = usize::from(packet[0] & 0x0f) * 4;
        if version != 4 || header_len < 20 || packet.len() < header_len {
            return;
        }
        let total_len = usize::from(u16::from_be_bytes([packet[2], packet[3]]));
        if total_len < header_len || total_len > packet.len() {
            return;
        }
        let fragment = u16::from_be_bytes([packet[6], packet[7]]) & 0x3fff;
        if fragment != 0 {
            // No reassembly: the guest stack does not fragment loopback-sized packets.
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
            return;
        }
        let protocol = packet[9];
        let source = [packet[12], packet[13], packet[14], packet[15]];
        let destination = [packet[16], packet[17], packet[18], packet[19]];
        let payload = &packet[header_len..total_len];
        let destination = Ipv4Addr::from(destination);
        if destination != self.config.gateway {
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
            return;
        }
        match protocol {
            IPPROTO_UDP => self.handle_udp(source, payload),
            IPPROTO_TCP => self.handle_tcp(source, payload),
            IPPROTO_ICMP => self.handle_icmp(source, payload),
            _ => self.stats.dropped = self.stats.dropped.wrapping_add(1),
        }
    }

    fn handle_udp(&mut self, source: [u8; 4], segment: &[u8]) {
        if segment.len() < 8 {
            return;
        }
        let source_port = u16::from_be_bytes([segment[0], segment[1]]);
        let destination_port = u16::from_be_bytes([segment[2], segment[3]]);
        let length = usize::from(u16::from_be_bytes([segment[4], segment[5]]));
        if length < 8 || length > segment.len() {
            return;
        }
        let payload = &segment[8..length];
        if self
            .udp
            .send_to(
                payload,
                SocketAddrV4::new(Ipv4Addr::LOCALHOST, destination_port),
            )
            .is_err()
        {
            self.stats.dropped = self.stats.dropped.wrapping_add(1);
            return;
        }
        if !self.udp_flows.iter().any(|flow| {
            flow.guest_ip == source
                && flow.guest_port == source_port
                && flow.host_port == destination_port
        }) {
            if self.udp_flows.len() >= MAX_UDP_FLOWS {
                self.udp_flows.remove(0);
            }
            self.udp_flows.push(UdpFlow {
                guest_ip: source,
                guest_port: source_port,
                host_port: destination_port,
            });
        }
    }

    fn flow_index(
        &self,
        source: [u8; 4],
        source_port: u16,
        destination_port: u16,
    ) -> Option<usize> {
        self.tcp_flows.iter().position(|flow| {
            flow.guest_ip == source
                && flow.guest_port == source_port
                && flow.host_port == destination_port
        })
    }

    fn handle_tcp(&mut self, source: [u8; 4], segment: &[u8]) {
        if segment.len() < 20 {
            return;
        }
        let source_port = u16::from_be_bytes([segment[0], segment[1]]);
        let destination_port = u16::from_be_bytes([segment[2], segment[3]]);
        let seq = u32::from_be_bytes([segment[4], segment[5], segment[6], segment[7]]);
        let flags = segment[13];
        let header_len = usize::from(segment[12] >> 4) * 4;
        if header_len < 20 || header_len > segment.len() {
            return;
        }
        let payload = &segment[header_len..];

        if flags & TCP_RST != 0 {
            if let Some(index) = self.flow_index(source, source_port, destination_port) {
                self.tcp_flows[index].dead = true;
            }
            return;
        }

        if flags & TCP_SYN != 0 && flags & TCP_ACK == 0 {
            if self
                .flow_index(source, source_port, destination_port)
                .is_some()
            {
                return;
            }
            if self.tcp_flows.len() >= MAX_TCP_FLOWS {
                self.stats.dropped = self.stats.dropped.wrapping_add(1);
                return;
            }
            let target = SocketAddrV4::new(Ipv4Addr::LOCALHOST, destination_port);
            let stream = match TcpStream::connect_timeout(
                &std::net::SocketAddr::V4(target),
                Duration::from_millis(50),
            ) {
                Ok(stream) => stream,
                Err(_) => {
                    self.send_rst(source, source_port, destination_port, seq);
                    return;
                }
            };
            let _ = stream.set_nonblocking(true);
            let _ = stream.set_nodelay(true);
            let our_seq = self.next_seq;
            self.next_seq = self.next_seq.wrapping_add(0x1_0000);
            let mut flow = TcpFlow::new(
                stream,
                source,
                source_port,
                destination_port,
                our_seq.wrapping_add(1),
            );
            flow.guest_seq = seq.wrapping_add(1);
            let frame = flow.segment(
                self.config.host_mac,
                self.config.mac,
                self.config.gateway,
                our_seq,
                TCP_SYN | TCP_ACK,
                &[],
            );
            self.stats.tcp_connect = self.stats.tcp_connect.wrapping_add(1);
            self.push_rx(frame);
            self.tcp_flows.push(flow);
            return;
        }

        let Some(index) = self.flow_index(source, source_port, destination_port) else {
            // A stray segment for a connection we do not know: answer with RST unless it was
            // itself a RST (handled above).
            self.send_rst(source, source_port, destination_port, seq);
            return;
        };

        // Scoped borrows: a segment is built while the flow is mutably borrowed, then the
        // frame is queued after the borrow ends. `push_rx` touches the backend's frame deque.
        let mut reply = None;
        {
            let flow = &mut self.tcp_flows[index];
            if flags & TCP_SYN != 0 && flags & TCP_ACK != 0 && flow.state == TcpState::SynSent {
                // The guest accepted the host-initiated connection.
                flow.guest_seq = seq.wrapping_add(1);
                flow.state = TcpState::Established;
                let ack = flow.our_seq;
                reply = Some(flow.segment(
                    self.config.host_mac,
                    self.config.mac,
                    self.config.gateway,
                    ack,
                    TCP_ACK,
                    &[],
                ));
            } else {
                if flow.state == TcpState::SynAckSent {
                    if flags & TCP_ACK == 0 {
                        return;
                    }
                    flow.state = TcpState::Established;
                }
                if !payload.is_empty() {
                    if seq == flow.guest_seq {
                        if flow.stream.write_all(payload).is_ok() {
                            flow.guest_seq = flow.guest_seq.wrapping_add(payload.len() as u32);
                        } else {
                            flow.dead = true;
                            return;
                        }
                    }
                    // Acknowledge every data segment, including a duplicate, so the peer's
                    // retransmit timer stops. The guest ring is lossless, so no reassembly
                    // queue is needed.
                    reply = Some(flow.segment(
                        self.config.host_mac,
                        self.config.mac,
                        self.config.gateway,
                        flow.our_seq,
                        TCP_ACK,
                        &[],
                    ));
                }
                if flags & TCP_FIN != 0 && seq.wrapping_add(payload.len() as u32) == flow.guest_seq
                {
                    flow.guest_seq = flow.guest_seq.wrapping_add(1);
                    flow.guest_fin = true;
                    if reply.is_none() {
                        reply = Some(flow.segment(
                            self.config.host_mac,
                            self.config.mac,
                            self.config.gateway,
                            flow.our_seq,
                            TCP_ACK,
                            &[],
                        ));
                    }
                    let _ = flow.stream.shutdown(std::net::Shutdown::Write);
                    if flow.host_eof {
                        flow.state = TcpState::Closed;
                        flow.dead = true;
                    } else {
                        flow.state = TcpState::Closing;
                    }
                }
            }
        }
        if let Some(frame) = reply {
            self.push_rx(frame);
        }
    }

    fn send_rst(&mut self, source: [u8; 4], source_port: u16, destination_port: u16, seq: u32) {
        let frame = tcp_frame(
            self.config.host_mac,
            self.config.mac,
            self.config.gateway.octets(),
            source,
            destination_port,
            source_port,
            seq,
            seq.wrapping_add(1),
            TCP_RST | TCP_ACK,
            &[],
            self.next_ip_id,
        );
        self.next_ip_id = self.next_ip_id.wrapping_add(1);
        self.push_rx(frame);
    }

    fn handle_icmp(&mut self, source: [u8; 4], icmp: &[u8]) {
        if icmp.len() < 8 || icmp[0] != 8 {
            return;
        }
        let mut reply = icmp.to_vec();
        reply[0] = 0;
        reply[2] = 0;
        reply[3] = 0;
        let checksum = checksum(&reply);
        reply[2..4].copy_from_slice(&checksum.to_be_bytes());
        let gateway = self.config.gateway.octets();
        let frame = ipv4_frame(
            self.config.host_mac,
            self.config.mac,
            gateway,
            source,
            IPPROTO_ICMP,
            &reply,
            self.next_ip_id,
        );
        self.next_ip_id = self.next_ip_id.wrapping_add(1);
        self.push_rx(frame);
    }
}

/// One virtio split-virtqueue descriptor.
#[derive(Clone, Copy, Debug)]
struct Descriptor {
    addr: u64,
    len: u32,
    flags: u16,
    next: u16,
}

/// Descriptor flag: the next descriptor in the chain is at 'next'.
const VRING_DESC_F_NEXT: u16 = 1;
/// Descriptor flag: the device writes this buffer.
const VRING_DESC_F_WRITE: u16 = 2;
/// Descriptor flag: indirect descriptor table (not negotiated).
const VRING_DESC_F_INDIRECT: u16 = 4;

/// Host-side progress through one virtqueue.
#[derive(Debug, Default)]
struct RingProgress {
    last_avail: u16,
    used_idx: u16,
    processed: u64,
}

impl RingProgress {
    fn reset(&mut self) {
        self.last_avail = 0;
        self.used_idx = 0;
        self.processed = 0;
    }
}

/// Host-side progress through the net device's RX and TX queues.
#[derive(Debug, Default)]
pub(crate) struct VirtioNetQueue {
    rx: RingProgress,
    tx: RingProgress,
    /// Frames moved from the backend into guest RX buffers.
    pub(crate) rx_frames: u64,
    /// Frames moved from guest TX buffers into the backend.
    pub(crate) tx_frames: u64,
}

impl VirtioNetQueue {
    /// Forget all queue progress after a reset or ring reconfiguration.
    pub(crate) fn reset(&mut self) {
        self.rx.reset();
        self.tx.reset();
        self.rx_frames = 0;
        self.tx_frames = 0;
    }

    /// Service both queues and the host backend.
    ///
    /// Returns true when at least one used-ring entry was written, so the caller can raise the
    /// used-ring interrupt. TX is drained before RX so a guest that sends a request and then
    /// refills RX buffers observes the reply on the same poll.
    pub(crate) fn process(
        &mut self,
        memory: &SystemMemory,
        rx_queue: Option<&VirtioQueueState>,
        tx_queue: Option<&VirtioQueueState>,
        backend: &mut HostNetwork,
    ) -> bool {
        let mut completed = false;
        if let Some(queue) = tx_queue
            && self.process_tx(memory, queue, backend)
        {
            completed = true;
        }
        backend.poll();
        if let Some(queue) = rx_queue
            && self.process_rx(memory, queue, backend)
        {
            completed = true;
        }
        completed
    }

    fn process_tx(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        backend: &mut HostNetwork,
    ) -> bool {
        if !valid_queue(queue) {
            self.tx.reset();
            return false;
        }
        let Ok(avail_idx) = read_u16(memory, queue.driver.wrapping_add(2)) else {
            return false;
        };
        let mut completed = false;
        for _ in 0..queue.num {
            if self.tx.last_avail == avail_idx {
                break;
            }
            let slot = u64::from(self.tx.last_avail % queue.num as u16);
            let Ok(head) = read_u16(memory, queue.driver.wrapping_add(4 + slot * 2)) else {
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                complete_used(memory, queue, &mut self.tx, head, 0);
                completed = true;
                continue;
            };
            let header_len = VIRTIO_NET_HDR_LEN as usize;
            let mut bytes = Vec::with_capacity(NET_FRAME_MAX + header_len);
            if read_chain(memory, &chain, &mut bytes, NET_FRAME_MAX + header_len)
                && bytes.len() >= header_len
                && bytes.len() <= header_len + NET_FRAME_MAX
            {
                backend.transmit(&bytes[header_len..]);
                self.tx_frames = self.tx_frames.wrapping_add(1);
            } else {
                backend.stats.dropped = backend.stats.dropped.wrapping_add(1);
            }
            complete_used(memory, queue, &mut self.tx, head, 0);
            completed = true;
        }
        completed
    }

    fn process_rx(
        &mut self,
        memory: &SystemMemory,
        queue: &VirtioQueueState,
        backend: &mut HostNetwork,
    ) -> bool {
        if !valid_queue(queue) {
            self.rx.reset();
            return false;
        }
        let Ok(avail_idx) = read_u16(memory, queue.driver.wrapping_add(2)) else {
            return false;
        };
        let mut completed = false;
        for _ in 0..queue.num {
            if self.rx.last_avail == avail_idx {
                break;
            }
            let Some(frame) = backend.receive() else {
                break;
            };
            let slot = u64::from(self.rx.last_avail % queue.num as u16);
            let Ok(head) = read_u16(memory, queue.driver.wrapping_add(4 + slot * 2)) else {
                backend.unread(frame);
                break;
            };
            let Some(chain) = chain(memory, queue, head) else {
                backend.unread(frame);
                complete_used(memory, queue, &mut self.rx, head, 0);
                completed = true;
                continue;
            };
            if chain
                .iter()
                .any(|descriptor| descriptor.flags & VRING_DESC_F_WRITE == 0)
            {
                backend.unread(frame);
                complete_used(memory, queue, &mut self.rx, head, 0);
                completed = true;
                continue;
            }
            let capacity: u64 = chain
                .iter()
                .map(|descriptor| u64::from(descriptor.len))
                .sum();
            let header_len = VIRTIO_NET_HDR_LEN as usize;
            let needed = header_len + frame.len();
            if capacity < needed as u64 {
                // A buffer that cannot hold this frame is returned empty instead of blocking
                // the whole RX ring; the guest driver will usually post a larger one next.
                backend.unread(frame);
                complete_used(memory, queue, &mut self.rx, head, 0);
                completed = true;
                continue;
            }
            let mut bytes = vec![0u8; needed];
            // Version-1 devices use the 12-byte header; num_buffers is part of it even
            // though this device never negotiates mergeable receive buffers.
            bytes[header_len - 2..header_len].copy_from_slice(&1u16.to_le_bytes());
            bytes[header_len..].copy_from_slice(&frame);
            if write_chain(memory, &chain, &bytes).is_err() {
                backend.unread(frame);
                break;
            }
            complete_used(memory, queue, &mut self.rx, head, needed as u32);
            self.rx_frames = self.rx_frames.wrapping_add(1);
            completed = true;
        }
        completed
    }
}

fn complete_used(
    memory: &SystemMemory,
    queue: &VirtioQueueState,
    progress: &mut RingProgress,
    head: u16,
    written: u32,
) {
    let used_slot = u64::from(progress.used_idx % queue.num as u16);
    let used_entry = queue.device.wrapping_add(4 + used_slot * 8);
    if write_u32(memory, used_entry, u32::from(head)).is_err()
        || write_u32(memory, used_entry + 4, written).is_err()
    {
        return;
    }
    progress.used_idx = progress.used_idx.wrapping_add(1);
    progress.last_avail = progress.last_avail.wrapping_add(1);
    progress.processed = progress.processed.wrapping_add(1);
    let _ = write_u16(memory, queue.device.wrapping_add(2), progress.used_idx);
}

fn valid_queue(queue: &VirtioQueueState) -> bool {
    queue.ready
        && queue.num != 0
        && queue.num <= 256
        && queue.num.is_power_of_two()
        && queue.desc != 0
        && queue.driver != 0
        && queue.device != 0
        && queue.desc.is_multiple_of(16)
        && queue.driver.is_multiple_of(2)
        && queue.device.is_multiple_of(4)
}

fn chain(memory: &SystemMemory, queue: &VirtioQueueState, head: u16) -> Option<Vec<Descriptor>> {
    if u32::from(head) >= queue.num {
        return None;
    }
    let mut descriptors = Vec::new();
    let mut index = head;
    for _ in 0..queue.num {
        if u32::from(index) >= queue.num {
            return None;
        }
        let address = queue.desc.wrapping_add(u64::from(index) * 16);
        let mut bytes = [0u8; 16];
        read_ram(memory, address, &mut bytes).ok()?;
        let descriptor = Descriptor {
            addr: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            len: u32::from_le_bytes(bytes[8..12].try_into().unwrap()),
            flags: u16::from_le_bytes(bytes[12..14].try_into().unwrap()),
            next: u16::from_le_bytes(bytes[14..16].try_into().unwrap()),
        };
        if descriptor.flags & VRING_DESC_F_INDIRECT != 0 {
            return None;
        }
        descriptors.push(descriptor);
        if descriptor.flags & VRING_DESC_F_NEXT == 0 {
            return Some(descriptors);
        }
        index = descriptor.next;
    }
    None
}

fn read_chain(
    memory: &SystemMemory,
    descriptors: &[Descriptor],
    out: &mut Vec<u8>,
    limit: usize,
) -> bool {
    for descriptor in descriptors {
        let remaining = limit.saturating_sub(out.len());
        if remaining == 0 {
            return false;
        }
        let len = (descriptor.len as usize).min(remaining);
        let start = out.len();
        out.resize(start + len, 0);
        if read_ram(memory, descriptor.addr, &mut out[start..]).is_err() {
            return false;
        }
    }
    true
}

fn write_chain(memory: &SystemMemory, descriptors: &[Descriptor], bytes: &[u8]) -> Result<(), ()> {
    let mut start = 0usize;
    for descriptor in descriptors {
        if start == bytes.len() {
            break;
        }
        let len = (descriptor.len as usize).min(bytes.len() - start);
        write_ram(memory, descriptor.addr, &bytes[start..start + len])?;
        start += len;
    }
    if start == bytes.len() {
        Ok(())
    } else {
        Err(())
    }
}

fn read_ram(memory: &SystemMemory, address: u64, buffer: &mut [u8]) -> Result<(), ()> {
    memory.ram().read(address, buffer).map_err(|_| ())
}

fn write_ram(memory: &SystemMemory, address: u64, buffer: &[u8]) -> Result<(), ()> {
    memory.ram().write(address, buffer).map_err(|_| ())
}

fn read_u16(memory: &SystemMemory, address: u64) -> Result<u16, ()> {
    let mut bytes = [0u8; 2];
    read_ram(memory, address, &mut bytes)?;
    Ok(u16::from_le_bytes(bytes))
}

fn write_u16(memory: &SystemMemory, address: u64, value: u16) -> Result<(), ()> {
    write_ram(memory, address, &value.to_le_bytes())
}

fn write_u32(memory: &SystemMemory, address: u64, value: u32) -> Result<(), ()> {
    write_ram(memory, address, &value.to_le_bytes())
}

// --- Packet construction ---------------------------------------------------------------

fn checksum(data: &[u8]) -> u16 {
    let mut sum = 0u32;
    let mut chunks = data.chunks_exact(2);
    for chunk in &mut chunks {
        sum += u32::from(u16::from_be_bytes([chunk[0], chunk[1]]));
    }
    if let Some(byte) = chunks.remainder().first() {
        sum += u32::from(*byte) << 8;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn l4_checksum(source: [u8; 4], destination: [u8; 4], protocol: u8, segment: &[u8]) -> u16 {
    let mut sum = 0u32;
    for pair in [source, destination] {
        sum += u32::from(u16::from_be_bytes([pair[0], pair[1]]));
        sum += u32::from(u16::from_be_bytes([pair[2], pair[3]]));
    }
    sum += u32::from(protocol);
    sum += segment.len() as u32;
    let mut chunks = segment.chunks_exact(2);
    for chunk in &mut chunks {
        sum += u32::from(u16::from_be_bytes([chunk[0], chunk[1]]));
    }
    if let Some(byte) = chunks.remainder().first() {
        sum += u32::from(*byte) << 8;
    }
    while sum >> 16 != 0 {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    !(sum as u16)
}

fn ethernet_frame(
    host_mac: [u8; 6],
    guest_mac: [u8; 6],
    ethertype: u16,
    payload: &[u8],
) -> Vec<u8> {
    let mut frame = Vec::with_capacity(ETH_HDR_LEN + payload.len());
    frame.extend_from_slice(&guest_mac);
    frame.extend_from_slice(&host_mac);
    frame.extend_from_slice(&ethertype.to_be_bytes());
    frame.extend_from_slice(payload);
    frame
}

fn ipv4_frame(
    host_mac: [u8; 6],
    guest_mac: [u8; 6],
    source: [u8; 4],
    destination: [u8; 4],
    protocol: u8,
    payload: &[u8],
    id: u16,
) -> Vec<u8> {
    let total = 20 + payload.len();
    let mut header = [0u8; 20];
    header[0] = 0x45;
    header[2..4].copy_from_slice(&(total as u16).to_be_bytes());
    header[4..6].copy_from_slice(&id.to_be_bytes());
    header[6..8].copy_from_slice(&0x4000u16.to_be_bytes());
    header[8] = 64;
    header[9] = protocol;
    header[12..16].copy_from_slice(&source);
    header[16..20].copy_from_slice(&destination);
    let header_checksum = checksum(&header);
    header[10..12].copy_from_slice(&header_checksum.to_be_bytes());
    let mut packet = Vec::with_capacity(total);
    packet.extend_from_slice(&header);
    packet.extend_from_slice(payload);
    ethernet_frame(host_mac, guest_mac, ETHERTYPE_IPV4, &packet)
}

#[allow(clippy::too_many_arguments)]
fn udp_frame(
    host_mac: [u8; 6],
    guest_mac: [u8; 6],
    source: [u8; 4],
    destination: [u8; 4],
    source_port: u16,
    destination_port: u16,
    payload: &[u8],
    id: u16,
) -> Vec<u8> {
    let length = 8 + payload.len();
    let mut segment = vec![0u8; length];
    segment[0..2].copy_from_slice(&source_port.to_be_bytes());
    segment[2..4].copy_from_slice(&destination_port.to_be_bytes());
    segment[4..6].copy_from_slice(&(length as u16).to_be_bytes());
    segment[8..].copy_from_slice(payload);
    let segment_checksum = l4_checksum(source, destination, IPPROTO_UDP, &segment);
    segment[6..8].copy_from_slice(&segment_checksum.to_be_bytes());
    ipv4_frame(
        host_mac,
        guest_mac,
        source,
        destination,
        IPPROTO_UDP,
        &segment,
        id,
    )
}

#[allow(clippy::too_many_arguments)]
fn tcp_frame(
    host_mac: [u8; 6],
    guest_mac: [u8; 6],
    source: [u8; 4],
    destination: [u8; 4],
    source_port: u16,
    destination_port: u16,
    seq: u32,
    ack: u32,
    flags: u8,
    payload: &[u8],
    id: u16,
) -> Vec<u8> {
    let mut segment = vec![0u8; 20 + payload.len()];
    segment[0..2].copy_from_slice(&source_port.to_be_bytes());
    segment[2..4].copy_from_slice(&destination_port.to_be_bytes());
    segment[4..8].copy_from_slice(&seq.to_be_bytes());
    segment[8..12].copy_from_slice(&ack.to_be_bytes());
    segment[12] = 5 << 4;
    segment[13] = flags;
    segment[14..16].copy_from_slice(&TCP_WINDOW.to_be_bytes());
    segment[20..].copy_from_slice(payload);
    let segment_checksum = l4_checksum(source, destination, IPPROTO_TCP, &segment);
    segment[16..18].copy_from_slice(&segment_checksum.to_be_bytes());
    ipv4_frame(
        host_mac,
        guest_mac,
        source,
        destination,
        IPPROTO_TCP,
        &segment,
        id,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Instant;

    const RAM: u64 = 0x4000_0000;
    const DESC: u64 = RAM + 0x1_0000;
    const AVAIL: u64 = RAM + 0x1_1000;
    const USED: u64 = RAM + 0x1_2000;
    const BUF: u64 = RAM + 0x1_4000;

    fn config() -> NetConfig {
        NetConfig::default()
    }

    fn guest_frame(ethertype: u16, payload: &[u8]) -> Vec<u8> {
        let config = config();
        ethernet_frame(config.host_mac, config.mac, ethertype, payload)
    }

    /// Build the IPv4/UDP frame a guest would transmit to the gateway.
    fn guest_udp(destination_port: u16, source_port: u16, payload: &[u8]) -> Vec<u8> {
        let config = config();
        udp_frame(
            config.mac,
            config.host_mac,
            config.guest_ip.octets(),
            config.gateway.octets(),
            source_port,
            destination_port,
            payload,
            7,
        )
    }

    fn guest_tcp(
        source_port: u16,
        destination_port: u16,
        seq: u32,
        ack: u32,
        flags: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        let config = config();
        tcp_frame(
            config.mac,
            config.host_mac,
            config.guest_ip.octets(),
            config.gateway.octets(),
            source_port,
            destination_port,
            seq,
            ack,
            flags,
            payload,
            8,
        )
    }

    /// Extract (source port, destination port, payload) from a gateway IPv4/UDP frame.
    fn udp_fields(frame: &[u8]) -> (u16, u16, Vec<u8>) {
        assert_eq!(u16::from_be_bytes([frame[12], frame[13]]), ETHERTYPE_IPV4);
        let ihl = usize::from(frame[14] & 0x0f) * 4;
        assert_eq!(frame[14 + 9], IPPROTO_UDP);
        let udp = &frame[14 + ihl..];
        let length = usize::from(u16::from_be_bytes([udp[4], udp[5]]));
        (
            u16::from_be_bytes([udp[0], udp[1]]),
            u16::from_be_bytes([udp[2], udp[3]]),
            udp[8..length].to_vec(),
        )
    }

    /// Extract (seq, ack, flags, payload) from a gateway IPv4/TCP frame.
    fn tcp_fields(frame: &[u8]) -> (u32, u32, u8, Vec<u8>) {
        assert_eq!(u16::from_be_bytes([frame[12], frame[13]]), ETHERTYPE_IPV4);
        let ihl = usize::from(frame[14] & 0x0f) * 4;
        assert_eq!(frame[14 + 9], IPPROTO_TCP);
        let tcp = &frame[14 + ihl..];
        let header = usize::from(tcp[12] >> 4) * 4;
        (
            u32::from_be_bytes([tcp[4], tcp[5], tcp[6], tcp[7]]),
            u32::from_be_bytes([tcp[8], tcp[9], tcp[10], tcp[11]]),
            tcp[13],
            tcp[header..].to_vec(),
        )
    }

    fn wait_frame(network: &mut HostNetwork) -> Vec<u8> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            network.poll();
            if let Some(frame) = network.receive() {
                return frame;
            }
            assert!(Instant::now() < deadline, "timed out waiting for a frame");
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn wait_frame_with(network: &mut HostNetwork, predicate: impl Fn(&[u8]) -> bool) -> Vec<u8> {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            network.poll();
            while let Some(frame) = network.receive() {
                if predicate(&frame) {
                    return frame;
                }
            }
            assert!(Instant::now() < deadline, "timed out waiting for a frame");
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn packet_builders_compute_valid_checksums() {
        let config = config();
        let frame = udp_frame(
            config.host_mac,
            config.mac,
            config.gateway.octets(),
            config.guest_ip.octets(),
            7,
            9,
            b"payload",
            1,
        );
        let ip = &frame[ETH_HDR_LEN..];
        assert_eq!(checksum(&ip[..20]), 0, "IPv4 header checksum");
        let udp = &ip[20..];
        assert_eq!(
            l4_checksum(
                config.gateway.octets(),
                config.guest_ip.octets(),
                IPPROTO_UDP,
                udp
            ),
            0,
            "UDP checksum"
        );

        let frame = tcp_frame(
            config.mac,
            config.host_mac,
            config.guest_ip.octets(),
            config.gateway.octets(),
            4000,
            5000,
            1,
            2,
            TCP_SYN | TCP_ACK,
            b"x",
            2,
        );
        let ip = &frame[ETH_HDR_LEN..];
        assert_eq!(checksum(&ip[..20]), 0);
        let tcp = &ip[20..];
        assert_eq!(
            l4_checksum(
                config.guest_ip.octets(),
                config.gateway.octets(),
                IPPROTO_TCP,
                tcp
            ),
            0,
            "TCP checksum"
        );
    }

    #[test]
    fn arp_and_icmp_are_answered_without_a_host_peer() {
        let mut network = HostNetwork::new(config()).unwrap();
        let net_config = config();
        // ARP request for the gateway.
        let mut arp = vec![0u8; 28];
        arp[0..2].copy_from_slice(&1u16.to_be_bytes());
        arp[2..4].copy_from_slice(&ETHERTYPE_IPV4.to_be_bytes());
        arp[4] = 6;
        arp[5] = 4;
        arp[6..8].copy_from_slice(&1u16.to_be_bytes());
        arp[8..14].copy_from_slice(&net_config.mac);
        arp[14..18].copy_from_slice(&net_config.guest_ip.octets());
        arp[24..28].copy_from_slice(&net_config.gateway.octets());
        network.transmit(&guest_frame(ETHERTYPE_ARP, &arp));
        let reply = network.receive().expect("ARP reply");
        assert_eq!(&reply[0..6], &net_config.mac);
        assert_eq!(&reply[6..12], &net_config.host_mac);
        assert_eq!(&reply[28..32], &net_config.gateway.octets());

        // ICMP echo request.
        let mut icmp = vec![0u8; 8 + 4];
        icmp[0] = 8;
        icmp[7] = 1;
        icmp[8..].copy_from_slice(b"ping");
        let icmp_checksum = checksum(&icmp);
        icmp[2..4].copy_from_slice(&icmp_checksum.to_be_bytes());
        let net_config = config();
        let ip = {
            let mut ip = vec![0u8; 20];
            ip[0] = 0x45;
            ip[2..4].copy_from_slice(&((20 + icmp.len()) as u16).to_be_bytes());
            ip[8] = 64;
            ip[9] = IPPROTO_ICMP;
            ip[12..16].copy_from_slice(&net_config.guest_ip.octets());
            ip[16..20].copy_from_slice(&net_config.gateway.octets());
            let sum = checksum(&ip);
            ip[10..12].copy_from_slice(&sum.to_be_bytes());
            ip.extend_from_slice(&icmp);
            ip
        };
        network.transmit(&guest_frame(ETHERTYPE_IPV4, &ip));
        let reply = network.receive().expect("ICMP reply");
        let payload = &reply[ETH_HDR_LEN + 20..];
        assert_eq!(payload[0], 0, "echo reply type");
        assert_eq!(payload[8..], b"ping"[..]);
    }

    #[test]
    fn udp_round_trip_through_a_host_echo_server() {
        let server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let port = server.local_addr().unwrap().port();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let mut buffer = [0u8; 256];
            let (len, peer) = server.recv_from(&mut buffer).unwrap();
            let mut echoed = b"echo:".to_vec();
            echoed.extend_from_slice(&buffer[..len]);
            server.send_to(&echoed, peer).unwrap();
            done_tx.send(()).unwrap();
        });

        let mut network = HostNetwork::new(config()).unwrap();
        network.transmit(&guest_udp(port, 40000, b"hello"));
        let reply = wait_frame(&mut network);
        let (source, destination, payload) = udp_fields(&reply);
        assert_eq!(source, port);
        assert_eq!(destination, 40000);
        assert_eq!(payload, b"echo:hello");
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        let stats = network.stats();
        assert_eq!(stats.udp_datagrams, 1);
        assert_eq!(stats.rx_frames, 1);
    }

    #[test]
    fn tcp_connect_echo_round_trip() {
        let listener = TcpListener::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let (done_tx, done_rx) = mpsc::channel();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buffer = [0u8; 5];
            stream.read_exact(&mut buffer).unwrap();
            stream.write_all(b"world").unwrap();
            done_tx.send(()).unwrap();
            // Keep the stream open until the client closes.
            let mut sink = [0u8; 1];
            let _ = stream.read(&mut sink);
        });

        let mut network = HostNetwork::new(config()).unwrap();
        // SYN.
        network.transmit(&guest_tcp(40000, port, 1000, 0, TCP_SYN, &[]));
        let reply = wait_frame_with(&mut network, |frame| {
            frame[ETH_HDR_LEN + 20 + 13] & TCP_SYN != 0
        });
        let (our_seq, ack, flags, payload) = tcp_fields(&reply);
        assert_eq!(flags & (TCP_SYN | TCP_ACK), TCP_SYN | TCP_ACK);
        assert!(payload.is_empty());
        assert_eq!(ack, 1001);
        // ACK the SYN-ACK, then send five bytes.
        network.transmit(&guest_tcp(
            40000,
            port,
            1001,
            our_seq.wrapping_add(1),
            TCP_ACK,
            &[],
        ));
        network.transmit(&guest_tcp(
            40000,
            port,
            1001,
            our_seq.wrapping_add(1),
            TCP_PSH | TCP_ACK,
            b"hello",
        ));
        let reply = wait_frame_with(&mut network, |frame| {
            !&frame[ETH_HDR_LEN + 20 + 20..].is_empty()
        });
        let (data_seq, data_ack, flags, payload) = tcp_fields(&reply);
        assert_eq!(payload, b"world");
        assert_eq!(flags & TCP_ACK, TCP_ACK);
        assert_eq!(data_seq, our_seq.wrapping_add(1));
        assert_eq!(data_ack, 1006);
        // FIN from the guest.
        network.transmit(&guest_tcp(
            40000,
            port,
            1006,
            data_seq.wrapping_add(5),
            TCP_FIN | TCP_ACK,
            &[],
        ));
        done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        handle.join().unwrap();
        assert!(network.stats().tcp_connect >= 1);
    }

    #[test]
    fn host_initiated_tcp_listener_connects_to_the_guest() {
        let mut network = HostNetwork::new(config()).unwrap();
        let port = network.listen(0).unwrap();
        let mut client = TcpStream::connect(SocketAddrV4::new(Ipv4Addr::LOCALHOST, port)).unwrap();
        client.set_nonblocking(true).unwrap();

        // The backend accepts the host client and sends a SYN to the guest.
        let syn = wait_frame_with(&mut network, |frame| {
            frame.len() >= ETH_HDR_LEN + 20 + 20 && frame[ETH_HDR_LEN + 20 + 13] & TCP_SYN != 0
        });
        let (our_seq, _, flags, _) = tcp_fields(&syn);
        assert_eq!(flags, TCP_SYN);
        // Guest accepts: SYN-ACK with its own sequence number.
        network.transmit(&guest_tcp(
            port,
            port,
            7000,
            our_seq.wrapping_add(1),
            TCP_SYN | TCP_ACK,
            &[],
        ));
        let ack = wait_frame_with(&mut network, |frame| {
            frame.len() == ETH_HDR_LEN + 20 + 20 && frame[ETH_HDR_LEN + 20 + 13] & TCP_ACK != 0
        });
        // The guest can send data to the host client.
        network.transmit(&guest_tcp(
            port,
            port,
            7001,
            0,
            TCP_PSH | TCP_ACK,
            b"fromguest",
        ));
        let mut received = [0u8; 9];
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            match client.peek(&mut received) {
                Ok(0) => panic!("host client closed"),
                Ok(_) => break,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    assert!(Instant::now() < deadline);
                    network.poll();
                    thread::sleep(Duration::from_millis(1));
                }
                Err(error) => panic!("peek: {error}"),
            }
        }
        let mut buffer = [0u8; 9];
        client.set_nonblocking(false).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client.read_exact(&mut buffer).unwrap();
        assert_eq!(&buffer, b"fromguest");
        let _ = ack;
        assert_eq!(network.stats().tcp_listen, 1);
    }

    fn memory() -> SystemMemory {
        SystemMemory::new(RAM, 0x10_0000)
    }

    fn put_u16(memory: &SystemMemory, address: u64, value: u16) {
        memory.ram().write(address, &value.to_le_bytes()).unwrap();
    }

    fn put_desc(memory: &SystemMemory, index: u16, addr: u64, len: u32, flags: u16, next: u16) {
        let at = DESC + u64::from(index) * 16;
        let mut bytes = [0u8; 16];
        bytes[0..8].copy_from_slice(&addr.to_le_bytes());
        bytes[8..12].copy_from_slice(&len.to_le_bytes());
        bytes[12..14].copy_from_slice(&flags.to_le_bytes());
        bytes[14..16].copy_from_slice(&next.to_le_bytes());
        memory.ram().write(at, &bytes).unwrap();
    }

    fn queue_state() -> VirtioQueueState {
        VirtioQueueState {
            num: 8,
            ready: true,
            desc: DESC,
            driver: AVAIL,
            device: USED,
            align: 0,
            pfn: 0,
        }
    }

    fn used_index(memory: &SystemMemory) -> u16 {
        let mut bytes = [0u8; 2];
        memory.ram().read(USED + 2, &mut bytes).unwrap();
        u16::from_le_bytes(bytes)
    }

    #[test]
    fn queues_move_a_udp_datagram_both_ways() {
        let server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let port = server.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let mut buffer = [0u8; 256];
            let (len, peer) = server.recv_from(&mut buffer).unwrap();
            server.send_to(&buffer[..len], peer).unwrap();
        });

        let mut memory = memory();
        let mut network = HostNetwork::new(config()).unwrap();
        let frame = guest_udp(port, 40000, b"queue");
        // TX descriptor 0: virtio header + frame in one buffer.
        let mut tx = vec![0u8; VIRTIO_NET_HDR_LEN as usize];
        tx.extend_from_slice(&frame);
        memory.ram().write(BUF, &tx).unwrap();
        put_desc(&mut memory, 0, BUF, tx.len() as u32, 0, 0);
        // RX descriptor 1: a writable buffer.
        put_desc(&mut memory, 1, BUF + 0x1000, 2048, VRING_DESC_F_WRITE, 0);
        // One available entry for TX queue (slot 0) and one for RX (slot 1).
        put_u16(&mut memory, AVAIL, 0);
        put_u16(&mut memory, AVAIL + 2, 1);
        put_u16(&mut memory, AVAIL + 4, 0);
        put_u16(&mut memory, USED, 0);
        put_u16(&mut memory, USED + 2, 0);
        let mut rx_avail = [0u8; 6];
        rx_avail[0..2].copy_from_slice(&0u16.to_le_bytes());
        rx_avail[2..4].copy_from_slice(&1u16.to_le_bytes());
        rx_avail[4..6].copy_from_slice(&1u16.to_le_bytes());
        memory.ram().write(AVAIL + 0x100, &rx_avail).unwrap();

        let tx_queue = queue_state();
        let mut rx_queue = queue_state();
        rx_queue.driver = AVAIL + 0x100;
        rx_queue.device = USED + 0x100;
        let mut queue = VirtioNetQueue::default();
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            queue.process(&memory, Some(&rx_queue), Some(&tx_queue), &mut network);
            let mut rx_used = [0u8; 2];
            memory.ram().read(USED + 0x100 + 2, &mut rx_used).unwrap();
            if u16::from_le_bytes(rx_used) != 0 {
                break;
            }
            assert!(Instant::now() < deadline, "no RX completion");
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(queue.tx_frames, 1);
        assert_eq!(queue.rx_frames, 1);
        let mut bytes = vec![0u8; 2048];
        memory.ram().read(BUF + 0x1000, &mut bytes).unwrap();
        assert_eq!(&bytes[..10], &[0u8; 10]);
        assert_eq!(
            u16::from_le_bytes(bytes[10..12].try_into().unwrap()),
            1,
            "version-1 RX header carries num_buffers"
        );
        let (_, destination, payload) = udp_fields(&bytes[VIRTIO_NET_HDR_LEN as usize..]);
        assert_eq!(destination, 40000);
        assert_eq!(payload, b"queue");
        let mut used = [0u8; 4];
        memory.ram().read(USED + 0x108, &mut used).unwrap();
        assert_eq!(
            u32::from_le_bytes(used),
            VIRTIO_NET_HDR_LEN + frame.len() as u32
        );
        handle.join().unwrap();
    }

    #[test]
    fn malformed_queues_and_chains_complete_without_panicking() {
        let mut memory = memory();
        let mut network = HostNetwork::new(config()).unwrap();
        let mut queue = VirtioNetQueue::default();
        let mut bad = queue_state();
        bad.ready = false;
        assert!(!queue.process(&memory, Some(&bad), Some(&bad), &mut network));
        bad = queue_state();
        bad.num = 3;
        assert!(!queue.process(&memory, Some(&bad), Some(&bad), &mut network));

        // A self-referential TX chain still completes and does not leave the ring stuck.
        put_desc(&mut memory, 0, BUF, 16, VRING_DESC_F_NEXT, 0);
        put_u16(&mut memory, AVAIL + 2, 1);
        put_u16(&mut memory, AVAIL + 4, 0);
        assert!(queue.process(&memory, None, Some(&queue_state()), &mut network));
        assert_eq!(used_index(&memory), 1);
    }

    #[test]
    fn rx_buffers_that_are_too_small_are_consumed_not_stuck() {
        let mut memory = memory();
        let mut network = HostNetwork::new(config()).unwrap();
        let frame = guest_frame(ETHERTYPE_IPV4, &[0u8; 100]);
        network.push_rx(frame);
        put_desc(&mut memory, 0, BUF, 16, VRING_DESC_F_WRITE, 0);
        put_u16(&mut memory, AVAIL + 2, 1);
        put_u16(&mut memory, AVAIL + 4, 0);
        let mut queue = VirtioNetQueue::default();
        assert!(queue.process(&memory, Some(&queue_state()), None, &mut network));
        assert_eq!(
            network.pending_rx(),
            1,
            "frame stays queued for a larger buffer"
        );
        assert_eq!(used_index(&memory), 1);
    }

    #[test]
    #[ignore = "measurement: prints virtio-net UDP throughput"]
    fn net_udp_throughput_measurement() {
        let server = UdpSocket::bind(SocketAddrV4::new(Ipv4Addr::LOCALHOST, 0)).unwrap();
        server
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let port = server.local_addr().unwrap().port();
        let handle = thread::spawn(move || {
            let mut buffer = [0u8; 2048];
            while let Ok((len, peer)) = server.recv_from(&mut buffer) {
                let _ = server.send_to(&buffer[..len], peer);
            }
        });

        let mut network = HostNetwork::new(config()).unwrap();
        let payload = [0x5au8; 64];
        let frames = 4096usize;
        let batch = 32usize;
        let mut received = 0usize;
        let start = Instant::now();
        let overall = start + Duration::from_secs(20);
        while received < frames {
            assert!(
                Instant::now() < overall,
                "throughput loop stalled at {received}: {:?} pending={} flows={}",
                network.stats(),
                network.pending_rx(),
                network.udp_flows.len()
            );
            for _ in 0..batch {
                network.transmit(&guest_udp(port, 40000, &payload));
            }
            let target = (received + batch).min(frames);
            let deadline = Instant::now() + Duration::from_secs(5);
            while received < target && Instant::now() < deadline {
                network.poll();
                while network.receive().is_some() {
                    received += 1;
                }
                if received < target {
                    thread::sleep(Duration::from_micros(50));
                }
            }
        }
        let elapsed = start.elapsed();
        let per_second = frames as f64 / elapsed.as_secs_f64();
        let bytes = frames * payload.len();
        eprintln!(
            "virtio-net UDP echo: {frames} datagrams / {:.3}s = {:.0} pps, {:.2} MiB/s (payload)",
            elapsed.as_secs_f64(),
            per_second,
            (bytes as f64 / elapsed.as_secs_f64()) / (1024.0 * 1024.0)
        );
        drop(network);
        let _ = handle.join();
    }
}
