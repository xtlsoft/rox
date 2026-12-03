/* Bare-metal virtio-net exerciser: MAC, ARP, UDP echo, TCP connect/echo. */
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;

#define NET_BASE 0x0a000200UL
#define UART_BASE 0x09000000UL

#ifndef UDP_PORT
#define UDP_PORT 7007
#endif
#ifndef TCP_PORT
#define TCP_PORT 7008
#endif

static const u8 gw_mac[6] = {0x52, 0x54, 0x00, 0x12, 0x34, 0x57};
static const u8 gw_ip[4] = {10, 0, 2, 2};
static const u8 my_ip[4] = {10, 0, 2, 15};
static u8 my_mac[6];

static int memcmp_(const u8 *a, const u8 *b, u32 len);

static void *memcpy(void *dst, const void *src, unsigned long len) {
    u8 *d = (u8 *)dst;
    const u8 *s = (const u8 *)src;
    while (len--) *d++ = *s++;
    return dst;
}
static void *memset(void *dst, int value, unsigned long len) {
    u8 *d = (u8 *)dst;
    while (len--) *d++ = (u8)value;
    return dst;
}

static void putc_(char c) { *(volatile u32 *)UART_BASE = (u32)c; }
static void puts_(const char *s) { while (*s) putc_(*s++); }
static void puthex(u32 value) {
    static const char digits[] = "0123456789abcdef";
    int shift;
    for (shift = 28; shift >= 0; shift -= 4) putc_(digits[(value >> shift) & 0xf]);
}

static u32 mmio_read(u64 offset) { return *(volatile u32 *)(NET_BASE + offset); }
static void mmio_write(u64 offset, u32 value) { *(volatile u32 *)(NET_BASE + offset) = value; }
static void dmb(void) { __asm__ volatile("dmb sy" ::: "memory"); }

struct desc { u64 addr; u32 len; u16 flags; u16 next; };
struct avail { u16 flags; u16 idx; u16 ring[8]; };
struct used_elem { u32 id; u32 len; };
struct used { u16 flags; u16 idx; struct used_elem ring[8]; };

static struct desc tx_desc[8] __attribute__((aligned(4096)));
static struct desc rx_desc[8] __attribute__((aligned(4096)));
static volatile struct avail tx_avail __attribute__((aligned(4096)));
static volatile struct avail rx_avail __attribute__((aligned(4096)));
static volatile struct used tx_used __attribute__((aligned(4096)));
static volatile struct used rx_used __attribute__((aligned(4096)));
static u8 tx_storage[2048] __attribute__((aligned(64)));
static u8 rx_storage[2048] __attribute__((aligned(64)));

static void setup_queue(u32 index, struct desc *desc, volatile struct avail *avail,
                        volatile struct used *used, u32 num) {
    u64 da = (u64)desc, aa = (u64)avail, ua = (u64)used;
    mmio_write(0x30, index);
    mmio_write(0x38, num);
    mmio_write(0x80, (u32)da);
    mmio_write(0x84, (u32)(da >> 32));
    mmio_write(0x90, (u32)aa);
    mmio_write(0x94, (u32)(aa >> 32));
    mmio_write(0xa0, (u32)ua);
    mmio_write(0xa4, (u32)(ua >> 32));
    mmio_write(0x44, 1);
}

static void tx_send(const u8 *frame, u32 len) {
    u16 index;
    memset(tx_storage, 0, 10);
    memcpy(tx_storage + 12, frame, len);
    tx_desc[0].addr = (u64)tx_storage;
    tx_desc[0].len = 12 + len;
    tx_desc[0].flags = 0;
    tx_desc[0].next = 0;
    index = tx_avail.idx;
    tx_avail.ring[index & 7] = 0;
    dmb();
    tx_avail.idx = (u16)(index + 1);
    dmb();
    mmio_write(0x50, 1);
    while (tx_used.idx != (u16)(index + 1)) { }
}

static u16 rx_expected;

static void rx_arm(void) {
    u16 index;
    rx_desc[0].addr = (u64)rx_storage;
    rx_desc[0].len = 2048;
    rx_desc[0].flags = 2;
    rx_desc[0].next = 0;
    index = rx_avail.idx;
    rx_avail.ring[index & 7] = 0;
    dmb();
    rx_avail.idx = (u16)(index + 1);
    rx_expected = rx_avail.idx;
    dmb();
    mmio_write(0x50, 0);
}

static u8 *rx_wait(u32 *length) {
    struct used_elem entry;
    while (rx_used.idx != rx_expected) { }
    entry = rx_used.ring[(u16)(rx_expected - 1) & 7];
    *length = entry.len >= 12 ? entry.len - 12 : 0;
    return rx_storage + 12;
}

static u16 csum(const u8 *data, u32 len) {
    u32 sum = 0;
    while (len > 1) { sum += ((u16)data[0] << 8) | data[1]; data += 2; len -= 2; }
    if (len) sum += (u16)data[0] << 8;
    while (sum >> 16) sum = (sum & 0xffff) + (sum >> 16);
    return (u16)~sum;
}

static u16 pseudo_csum(const u8 *src, const u8 *dst, u8 proto, const u8 *segment, u32 len) {
    u32 sum = 0;
    int i;
    for (i = 0; i < 4; i += 2) {
        sum += ((u16)src[i] << 8) | src[i + 1];
        sum += ((u16)dst[i] << 8) | dst[i + 1];
    }
    sum += proto;
    sum += len;
    while (len > 1) { sum += ((u16)segment[0] << 8) | segment[1]; segment += 2; len -= 2; }
    if (len) sum += (u16)segment[0] << 8;
    while (sum >> 16) sum = (sum & 0xffff) + (sum >> 16);
    return (u16)~sum;
}

static void ethernet(u8 *frame, const u8 *dst, u16 type) {
    memcpy(frame, dst, 6);
    memcpy(frame + 6, my_mac, 6);
    frame[12] = (u8)(type >> 8);
    frame[13] = (u8)type;
}

static u32 ipv4(u8 *frame, u8 proto, const u8 *src, const u8 *dst, u32 payload) {
    u8 *ip = frame + 14;
    u16 sum;
    memset(ip, 0, 20);
    ip[0] = 0x45;
    ip[2] = (u8)((20 + payload) >> 8);
    ip[3] = (u8)(20 + payload);
    ip[4] = 0x12;
    ip[5] = 0x34;
    ip[6] = 0x40;
    ip[8] = 64;
    ip[9] = proto;
    memcpy(ip + 12, src, 4);
    memcpy(ip + 16, dst, 4);
    sum = csum(ip, 20);
    ip[10] = (u8)(sum >> 8);
    ip[11] = (u8)sum;
    return 14 + 20;
}

static u32 udp_frame(u8 *frame, u16 dst_port, u16 src_port, const u8 *payload, u32 len) {
    u32 start;
    u8 *udp;
    u16 sum;
    ethernet(frame, gw_mac, 0x0800);
    start = ipv4(frame, 17, my_ip, gw_ip, 8 + len);
    udp = frame + start;
    udp[0] = (u8)(src_port >> 8);
    udp[1] = (u8)src_port;
    udp[2] = (u8)(dst_port >> 8);
    udp[3] = (u8)dst_port;
    udp[4] = (u8)((8 + len) >> 8);
    udp[5] = (u8)(8 + len);
    memcpy(udp + 8, payload, len);
    sum = pseudo_csum(my_ip, gw_ip, 17, udp, 8 + len);
    udp[6] = (u8)(sum >> 8);
    udp[7] = (u8)sum;
    return start + 8 + len;
}

static u32 tcp_frame(u8 *frame, u16 dst_port, u16 src_port, u32 seq, u32 ack,
                     u8 flags, const u8 *payload, u32 len) {
    u8 *tcp;
    u16 sum;
    u32 start;
    ethernet(frame, gw_mac, 0x0800);
    start = ipv4(frame, 6, my_ip, gw_ip, 20 + len);
    tcp = frame + start;
    memset(tcp, 0, 20);
    tcp[0] = (u8)(src_port >> 8);
    tcp[1] = (u8)src_port;
    tcp[2] = (u8)(dst_port >> 8);
    tcp[3] = (u8)dst_port;
    tcp[4] = (u8)(seq >> 24); tcp[5] = (u8)(seq >> 16);
    tcp[6] = (u8)(seq >> 8); tcp[7] = (u8)seq;
    tcp[8] = (u8)(ack >> 24); tcp[9] = (u8)(ack >> 16);
    tcp[10] = (u8)(ack >> 8); tcp[11] = (u8)ack;
    tcp[12] = 5 << 4;
    tcp[13] = flags;
    tcp[14] = 0xff; tcp[15] = 0xff;
    memcpy(tcp + 20, payload, len);
    sum = pseudo_csum(my_ip, gw_ip, 6, tcp, 20 + len);
    tcp[16] = (u8)(sum >> 8);
    tcp[17] = (u8)sum;
    return start + 20 + len;
}

static u32 be32(const u8 *p) {
    return ((u32)p[0] << 24) | ((u32)p[1] << 16) | ((u32)p[2] << 8) | p[3];
}
static u16 be16(const u8 *p) { return (u16)(((u16)p[0] << 8) | p[1]); }
static int memcmp_(const u8 *a, const u8 *b, u32 len) {
    while (len--) if (*a++ != *b++) return 1;
    return 0;
}

static void net_init(void) {
    u32 lo, hi, status;
    int i;
    for (i = 0; i < 6; i++) my_mac[i] = *(volatile u8 *)(NET_BASE + 0x100 + i);
    if (my_mac[0] == 0x52 && my_mac[1] == 0x54 && my_mac[2] == 0x00 &&
        my_mac[3] == 0x12 && my_mac[4] == 0x34 && my_mac[5] == 0x56) {
        puts_("MAC_OK\n");
    } else {
        puts_("MAC_BAD\n");
        return;
    }
    mmio_write(0x70, 0);
    mmio_write(0x70, 1);
    mmio_write(0x70, 1 | 2);
    mmio_write(0x14, 0);
    lo = mmio_read(0x10);
    mmio_write(0x14, 1);
    hi = mmio_read(0x10);
    mmio_write(0x24, 0);
    mmio_write(0x20, lo);
    mmio_write(0x24, 1);
    mmio_write(0x20, hi);
    mmio_write(0x70, 1 | 2 | 8);
    status = mmio_read(0x70);
    if (!(status & 8)) { puts_("FEATURES_BAD\n"); return; }
    setup_queue(0, rx_desc, &rx_avail, &rx_used, 8);
    setup_queue(1, tx_desc, &tx_avail, &tx_used, 8);
    mmio_write(0x70, 1 | 2 | 8 | 4);
}

static void send_arp(void) {
    u8 frame[64];
    u8 *arp;
    memset(frame, 0, sizeof(frame));
    ethernet(frame, gw_mac, 0x0806);
    arp = frame + 14;
    arp[0] = 0; arp[1] = 1; arp[2] = 8; arp[3] = 0;
    arp[4] = 6; arp[5] = 4; arp[6] = 0; arp[7] = 1;
    memcpy(arp + 8, my_mac, 6);
    memcpy(arp + 14, my_ip, 4);
    memset(arp + 18, 0, 6);
    memcpy(arp + 24, gw_ip, 4);
    tx_send(frame, 14 + 28);
}

static int check_arp_reply(u8 *frame, u32 len) {
    u32 i;
    if (len < 42) { puts_("ARP_SHORT "); puthex(len); puts_("\n"); return 0; }
    if (frame[12] != 0x08 || frame[13] != 0x06) {
        puts_("ARP_TYPE "); puthex(frame[12]); puthex(frame[13]); puts_("\n"); return 0;
    }
    if (frame[14 + 6] != 0 || frame[14 + 7] != 2) {
        puts_("ARP_OPER "); puthex(frame[14 + 6]); puthex(frame[14 + 7]); puts_("\n"); return 0;
    }
    for (i = 0; i < 6; i++) if (frame[6 + i] != gw_mac[i]) return 0;
    for (i = 0; i < 4; i++) if (frame[14 + 24 + i] != my_ip[i]) {
        puts_("ARP_TPA "); puthex(frame[14 + 24 + i]); puts_("\n"); return 0;
    }
    return 1;
}

static int check_udp_echo(u8 *frame, u32 len, const u8 *payload, u32 payload_len) {
    u8 *udp;
    if (len < 14 + 20 + 8 + payload_len) return 0;
    if (frame[12] != 0x08 || frame[13] != 0x00) return 0;
    if (frame[14 + 9] != 17) return 0;
    udp = frame + 14 + 20;
    if (be16(udp) != UDP_PORT || be16(udp + 2) != 40000) return 0;
    if (memcmp_(udp + 8, payload, payload_len)) return 0;
    return 1;
}

static void run_protocols(void) {
    u8 frame[1600];
    u8 *reply;
    u32 len;
    static const u8 udp_payload[] = "ROX_UDP_PING";
    static const u8 tcp_payload[] = "hello";
    u32 syn_seq = 1000;
    u32 server_seq;

    rx_arm();
    send_arp();
    reply = rx_wait(&len);
    if (!check_arp_reply(reply, len)) { puts_("ARP_BAD\n"); return; }
    puts_("ARP_OK\n");

    rx_arm();
    len = udp_frame(frame, UDP_PORT, 40000, udp_payload, sizeof(udp_payload) - 1);
    tx_send(frame, len);
    reply = rx_wait(&len);
    if (!check_udp_echo(reply, len, udp_payload, sizeof(udp_payload) - 1)) {
        puts_("UDP_BAD\n");
        return;
    }
    puts_("UDP_OK\n");

    rx_arm();
    len = tcp_frame(frame, TCP_PORT, 40000, syn_seq, 0, 0x02, 0, 0);
    tx_send(frame, len);
    reply = rx_wait(&len);
    if (len < 14 + 20 + 20) { puts_("TCP_BAD len\n"); return; }
    if (reply[12] != 0x08 || reply[13] != 0x00 || reply[14 + 9] != 6) {
        puts_("TCP_BAD ip\n"); return;
    }
    {
        u8 *tcp = reply + 14 + 20;
        if ((tcp[13] & 0x12) != 0x12) { puts_("TCP_BAD synack\n"); return; }
        server_seq = be32(tcp + 4);
        if (be32(tcp + 8) != syn_seq + 1) { puts_("TCP_BAD ack\n"); return; }
    }
    rx_arm();
    len = tcp_frame(frame, TCP_PORT, 40000, syn_seq + 1, server_seq + 1, 0x10, 0, 0);
    tx_send(frame, len);
    rx_arm();
    len = tcp_frame(frame, TCP_PORT, 40000, syn_seq + 1, server_seq + 1, 0x18,
                    tcp_payload, sizeof(tcp_payload) - 1);
    tx_send(frame, len);
    reply = rx_wait(&len);
    if (len < 14 + 20 + 20) { puts_("TCP_BAD data len\n"); return; }
    {
        u8 *tcp = reply + 14 + 20;
        u32 tcp_header = (u32)(tcp[12] >> 4) * 4;
        if ((tcp[13] & 0x10) == 0) { puts_("TCP_BAD noack\n"); return; }
        if (be32(tcp + 4) != server_seq + 1) { puts_("TCP_BAD seq\n"); return; }
        if (be32(tcp + 8) != syn_seq + 1 + (sizeof(tcp_payload) - 1)) {
            puts_("TCP_BAD ack2\n"); return;
        }
        if (len < 14 + 20 + tcp_header + 5 ||
            memcmp_(tcp + tcp_header, (const u8 *)"world", 5)) {
            puts_("TCP_BAD echo\n"); return;
        }
    }
    rx_arm();
    len = tcp_frame(frame, TCP_PORT, 40000, syn_seq + 1 + (sizeof(tcp_payload) - 1),
                    server_seq + 1 + 5, 0x11, 0, 0);
    tx_send(frame, len);
    (void)rx_wait(&len);
    puts_("TCP_OK\n");
}

void _start(void) {
    *(volatile u32 *)(UART_BASE + 0x30) = 0x301;
    *(volatile u32 *)(UART_BASE + 0x2c) = 0x70;
    puts_("NET_GUEST\n");
    net_init();
    run_protocols();
    puts_("NET_DONE\n");
    __asm__ volatile("movz x0, #0x8400, lsl #16\n\tmovk x0, #0x0008\n\thvc #0" ::: "x0", "memory");
    for (;;) { }
}
