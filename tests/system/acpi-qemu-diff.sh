#!/usr/bin/env bash
# Differential check for the ACPI tables emitted by rox-system.
#
# QEMU 8.2's virt machine generates its own ACPI tables (including MADT, IORT and MCFG)
# for the same GICv3/ITS/PCIe topology. A tiny bare-metal AArch64 program reads the
# etc/acpi/rsdp and etc/acpi/tables files from QEMU's fw_cfg and prints them; this script
# then compares the encoding (table/subtable lengths, checksums, node offsets, ID-mapping
# references and the shared GIC/ITS bases) with the tables produced by
# acpi::tests::qemu_differential_fixture.
#
# This is NOT a Linux ACPI boot gate: the guest never enters Linux or an ACPI interpreter.
# It only checks that rox's table bytes are structurally compatible with QEMU's.
#
# Exit codes: 0 = match, 1 = mismatch, 2 = skipped (toolchain/qemu unavailable).
set -uo pipefail

root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root" || exit 1

skip() { printf 'acpi-qemu-diff: SKIP: %s\n' "$*" >&2; exit 2; }
fail() { printf 'acpi-qemu-diff: FAIL: %s\n' "$*" >&2; exit 1; }

command -v qemu-system-aarch64 >/dev/null 2>&1 || skip "qemu-system-aarch64 is missing"
command -v aarch64-linux-gnu-gcc >/dev/null 2>&1 || skip "aarch64-linux-gnu-gcc is missing"
command -v python3 >/dev/null 2>&1 || skip "python3 is missing"

tmp="$(mktemp -d "$PWD/target/acpi-qemu-diff.XXXXXX")" || fail "mktemp failed"
trap 'rm -rf "$tmp"' EXIT INT TERM

cat > "$tmp/dump.c" <<'EOF'
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long u64;

#define UART ((volatile u8 *)0x09000000)
#define FWCFG ((volatile u8 *)0x09020000)
#define MAX_TABLES 0x20000

static void putc(char c) {
    while (UART[0x18] & 0x20) {
    }
    UART[0] = (u8)c;
}

static void puts_(const char *s) {
    while (*s) putc(*s++);
}

static void hex(u64 value, int digits) {
    for (int i = digits - 1; i >= 0; i--) {
        int d = (int)((value >> (i * 4)) & 15);
        putc(d < 10 ? (char)('0' + d) : (char)('a' + d - 10));
    }
}

static void hexline(const u8 *p, u32 n) {
    for (u32 i = 0; i < n; i++) hex(p[i], 2);
    putc('\n');
}

static int streq(const char *a, const char *b) {
    while (*a && *a == *b) {
        a++;
        b++;
    }
    return *a == *b;
}

static u16 bswap16(u16 v) {
    return (u16)((v >> 8) | (v << 8));
}

static u32 bswap32(u32 v) {
    return __builtin_bswap32(v);
}

static int legacy_read(u16 selector, u8 *buffer, u32 length) {
    *(volatile u16 *)(FWCFG + 8) = bswap16(selector);
    for (u32 i = 0; i < length; i++) buffer[i] = FWCFG[0];
    return 0;
}

struct fw_file {
    u32 size;
    u16 select;
    u16 reserved;
    char name[56];
} __attribute__((packed));

static u8 directory[4096];
static u8 rsdp[64];
static u8 tables[MAX_TABLES];

__attribute__((used)) void main_(u64 dtb) {
    (void)dtb;
    legacy_read(0x19, directory, sizeof(directory));
    u32 count = bswap32(*(u32 *)directory);
    u32 offset = 4;
    for (u32 i = 0; i < count && offset + 64 <= sizeof(directory); i++, offset += 64) {
        struct fw_file *file = (struct fw_file *)(directory + offset);
        u32 size = bswap32(file->size);
        u16 selector = bswap16(file->select);
        if (streq(file->name, "etc/acpi/rsdp") && size <= sizeof(rsdp)) {
            legacy_read(selector, rsdp, size);
            puts_("QEMU-RSDP ");
            hexline(rsdp, size);
        } else if (streq(file->name, "etc/acpi/tables") && size <= sizeof(tables)) {
            legacy_read(selector, tables, size);
            puts_("QEMU-TABLES ");
            hexline(tables, size);
        }
    }
    puts_("QEMU-DONE\n");
}
EOF

cat > "$tmp/start.S" <<'EOF'
.section .text
.global _start
_start:
    adrp x1, stack_top
    add  x1, x1, :lo12:stack_top
    mov  sp, x1
    bl   main_
1:  wfe
    b 1b
.section .bss
.align 12
stack: .skip 65536
stack_top:
EOF

cat > "$tmp/link.ld" <<'EOF'
ENTRY(_start)
SECTIONS {
    . = 0x40000000;
    .text : { *(.text*) }
    .rodata : { *(.rodata*) }
    .data : { *(.data*) }
    .bss : { *(.bss*) }
}
EOF

aarch64-linux-gnu-gcc -O2 -nostdlib -ffreestanding -fno-stack-protector \
    -Wl,-T,"$tmp/link.ld" -o "$tmp/dump" "$tmp/dump.c" "$tmp/start.S" \
    || fail "cannot build the fw_cfg dumper"

# QEMU keeps running after the dumper finishes, so a timeout is expected; the output is the
# fixture.
timeout 30 qemu-system-aarch64 -M virt,gic-version=3 -cpu cortex-a57 -m 128M \
    -nographic -kernel "$tmp/dump" > "$tmp/qemu.txt" 2>/dev/null
[ -s "$tmp/qemu.txt" ] || fail "QEMU produced no ACPI dump"
grep -q '^QEMU-DONE$' "$tmp/qemu.txt" || fail "the QEMU guest did not finish"

ROX_ACPI=1 cargo test -q -p rox-system qemu_differential_fixture -- --ignored --nocapture \
    > "$tmp/rox.txt" 2>&1 || {
        cat "$tmp/rox.txt" >&2
        fail "the rox ACPI fixture test failed"
    }

python3 - "$tmp/qemu.txt" "$tmp/rox.txt" <<'PY' || fail "ACPI table differential mismatch"
import sys

qemu_path, rox_path = sys.argv[1], sys.argv[2]


def checksum(data):
    return sum(data) & 0xFF


def table_header(data, offset=0):
    if offset + 36 > len(data):
        return None
    signature = bytes(data[offset:offset + 4])
    if not all(0x20 <= c < 0x7F for c in signature):
        return None
    length = int.from_bytes(data[offset + 4:offset + 8], "little")
    return signature, length


def walk_tables(blob):
    tables = {}
    offset = 0
    while offset + 36 <= len(blob):
        header = table_header(blob, offset)
        if header is None:
            break
        signature, length = header
        if length < 36 or offset + length > len(blob):
            break
        tables[signature] = blob[offset:offset + length]
        offset += length
    return tables


def subtable_types(madt):
    out = []
    offset = 44
    while offset < len(madt):
        kind = madt[offset]
        length = madt[offset + 1]
        out.append((kind, length))
        if length < 2:
            break
        offset += length
    return out


qemu_rsdp = None
qemu_tables = None
for line in open(qemu_path, encoding="ascii"):
    if line.startswith("QEMU-RSDP "):
        qemu_rsdp = bytes.fromhex(line.split()[1])
    elif line.startswith("QEMU-TABLES "):
        qemu_tables = bytes.fromhex(line.split()[1])
if qemu_rsdp is None or qemu_tables is None:
    raise SystemExit("missing QEMU ACPI fixture")

rox = {}
for line in open(rox_path, encoding="utf-8", errors="replace"):
    if line.startswith("ROX-ACPI "):
        _, name, value = line.split()
        rox[name] = bytes.fromhex(value)
for name in ("RSDP", "XSDT", "MADT", "IORT", "MCFG"):
    if name not in rox:
        raise SystemExit(f"missing rox table {name}")

# QEMU's fw_cfg blobs are unfinalized templates: their checksum fields are zero and the
# firmware patches the checksum when it installs them. Compare the RSDP fields with QEMU,
# and check the checksums only on rox's finalized tables.
assert qemu_rsdp[:8] == rox["RSDP"][:8] == b"RSD PTR "
assert qemu_rsdp[15] == rox["RSDP"][15] == 2
assert len(rox["RSDP"]) == 36 and len(qemu_rsdp) == 36
assert checksum(rox["RSDP"][:20]) == 0 and checksum(rox["RSDP"]) == 0

qemu = walk_tables(qemu_tables)
for signature in (b"APIC", b"IORT", b"MCFG", b"XSDT"):
    assert signature in qemu, f"QEMU did not emit {signature!r}"

# XSDT: rox's checksum is finalized; both tables have an 8-byte-aligned entry array.
for name, table in (("QEMU", qemu[b"XSDT"]), ("rox", rox["XSDT"])):
    length = int.from_bytes(table[4:8], "little")
    assert length == len(table) and (length - 36) % 8 == 0, f"{name} XSDT length"
assert checksum(rox["XSDT"]) == 0, "rox XSDT checksum"

# MADT: same subtable kinds and lengths (GICD, GICC, GICR, GIC-ITS) and the same GIC bases.
qemu_madt = qemu[b"APIC"]
rox_madt = rox["MADT"]
assert checksum(rox_madt) == 0
assert subtable_types(qemu_madt) == subtable_types(rox_madt) == [
    (0x0C, 24),
    (0x0B, 80),
    (0x0E, 16),
    (0x0F, 20),
], (subtable_types(qemu_madt), subtable_types(rox_madt))


def madt_entries(madt):
    found = {}
    offset = 44
    while offset < len(madt):
        kind = madt[offset]
        length = madt[offset + 1]
        found[kind] = madt[offset:offset + length]
        offset += length
    return found


qm, rm = madt_entries(qemu_madt), madt_entries(rox_madt)
assert int.from_bytes(qm[0x0C][8:16], "little") == int.from_bytes(rm[0x0C][8:16], "little")
assert int.from_bytes(qm[0x0E][4:12], "little") == int.from_bytes(rm[0x0E][4:12], "little")
assert int.from_bytes(qm[0x0F][8:16], "little") == int.from_bytes(rm[0x0F][8:16], "little")
assert qm[0x0F][4:8] == rm[0x0F][4:8]
assert qm[0x0B][2:4] == rm[0x0B][2:4]  # GICC reserved
assert qm[0x0B][12:16] == rm[0x0B][12:16]  # enabled flag

# IORT: ITS group then PCI root complex; same node lengths/revisions and mapping encoding.
qemu_iort = qemu[b"IORT"]
rox_iort = rox["IORT"]
assert checksum(rox_iort) == 0


def iort_nodes(iort):
    count = int.from_bytes(iort[36:40], "little")
    offset = int.from_bytes(iort[40:44], "little")
    nodes = []
    for _ in range(count):
        kind = iort[offset]
        length = int.from_bytes(iort[offset + 1:offset + 3], "little")
        nodes.append(iort[offset:offset + length])
        offset += length
    assert offset == len(iort), "IORT node walk must consume the table"
    return nodes


qn, rn = iort_nodes(qemu_iort), iort_nodes(rox_iort)
assert [(n[0], len(n), n[3]) for n in qn] == [(n[0], len(n), n[3]) for n in rn]
assert [n[0] for n in qn] == [0x00, 0x02]
# ITS group: one ITS, and the root complex mapping references it.
assert qn[0][16:20] == rn[0][16:20] == (1).to_bytes(4, "little")
for name, nodes in (("QEMU", qn), ("rox", rn)):
    root = nodes[1]
    mapping_count = int.from_bytes(root[8:12], "little")
    mapping_offset = int.from_bytes(root[12:16], "little")
    assert mapping_count == 1 and mapping_offset == 36, name
    mapping = root[mapping_offset:mapping_offset + 20]
    assert int.from_bytes(mapping[0:4], "little") == 0, name
    assert int.from_bytes(mapping[4:8], "little") == 0xFFFF, name
    assert int.from_bytes(mapping[8:12], "little") == 0, name
    assert int.from_bytes(mapping[12:16], "little") == 48, name
    assert int.from_bytes(mapping[16:20], "little") == 0, name
    assert root[16:24] == bytes.fromhex("0100000000000003"), name  # fully coherent
    assert root[24:28] == (0).to_bytes(4, "little"), name  # no ATS/PRI
    assert root[28:32] == (0).to_bytes(4, "little"), name  # segment 0
    assert root[32] == 64, name  # 64-bit address limit

# MCFG: one allocation, same header/allocation layout, checksum and address/segment fields.
qemu_mcfg = qemu[b"MCFG"]
rox_mcfg = rox["MCFG"]
assert checksum(rox_mcfg) == 0
assert len(qemu_mcfg) == len(rox_mcfg) == 60
for name, mcfg in (("QEMU", qemu_mcfg), ("rox", rox_mcfg)):
    assert int.from_bytes(mcfg[44:52], "little") != 0, name
    assert int.from_bytes(mcfg[52:54], "little") == 0, name
    assert mcfg[54] == 0, name
    assert mcfg[56:60] == b"\0" * 4, name

print("acpi-qemu-diff: PASS (RSDP, XSDT, MADT, IORT and MCFG match QEMU's encoding)")
PY
