#!/usr/bin/env python3
"""Print rox-thunks signatures (crates/rox-thunks/src/sig.rs) for functions of an aarch64 ELF.

Usage: tools/thunks/siggen.py ELF SYMBOL...   (the symbol table or the dynamic one)

Each line gives the routine's length, its first two words, the FNV-1a hash of its normalised
words and its outgoing direct branches (which the table must name as `calls`). A conditional
branch out of the routine or a PC-relative data reference (ADR/ADRP/LDR literal) is flagged:
such a routine cannot be recognised by its own words alone.
"""
import struct, sys

def parse(path):
    data = open(path, 'rb').read()
    assert data[:4] == b'\x7fELF' and data[4] == 2
    (e_shoff,) = struct.unpack_from('<Q', data, 0x28)
    (e_phoff,) = struct.unpack_from('<Q', data, 0x20)
    e_phentsize, e_phnum, e_shentsize, e_shnum = struct.unpack_from('<HHHH', data, 0x36)
    loads = []
    for i in range(e_phnum):
        p_type, p_flags, p_off, p_vaddr, _, p_filesz = struct.unpack_from('<IIQQQQ', data, e_phoff + i * e_phentsize)
        if p_type == 1:
            loads.append((p_vaddr, p_off, p_filesz))
    shdrs = []
    for i in range(e_shnum):
        shdrs.append(struct.unpack_from('<IIQQQQIIQQ', data, e_shoff + i * e_shentsize))
    syms = {}
    for sh in shdrs:
        if sh[1] in (2, 11):  # SYMTAB, DYNSYM
            strtab = shdrs[sh[6]]
            for j in range(sh[5] // 24):
                st_name, st_info, _, st_shndx, st_value, st_size = struct.unpack_from('<IBBHQQ', data, sh[4] + j * 24)
                if st_info & 0xf != 2 or st_size == 0:
                    continue
                o = strtab[4] + st_name
                name = data[o:data.index(b'\0', o)].decode()
                syms.setdefault(name, (st_value, st_size))
    def read(vaddr, n):
        for v, o, sz in loads:
            if v <= vaddr and vaddr + n <= v + sz:
                return data[o + vaddr - v:o + vaddr - v + n]
        raise KeyError(hex(vaddr))
    return syms, read

def fnv(words):
    h = 0xcbf29ce484222325
    for w in words:
        for b in struct.pack('<I', w):
            h ^= b
            h = (h * 0x100000001b3) & 0xffffffffffffffff
    return h

def sig(syms, read, name):
    addr, size = syms[name]
    raw = read(addr, size)
    words = list(struct.unpack('<%dI' % (size // 4), raw))
    ext = []
    norm = []
    for i, w in enumerate(words):
        off = 4 * i
        if w & 0x7C000000 == 0x14000000:
            imm = w & 0x3FFFFFF
            if imm & 0x2000000:
                imm -= 0x4000000
            tgt = off + 4 * imm
            if tgt < 0 or tgt >= size:
                byaddr = [n for n, (a, s) in syms.items() if a == addr + tgt]
                ext.append((off, byaddr))
                w &= 0xFC000000
        if w & 0x9F000000 in (0x10000000, 0x90000000) or w & 0x3B000000 == 0x18000000:
            ext.append((off, ['PC-RELATIVE DATA!']))
        cond = None
        if w & 0xFF000010 == 0x54000000 or w & 0x7E000000 == 0x34000000:
            cond = ((w >> 5) & 0x7FFFF, 19)
        elif w & 0x7E000000 == 0x36000000:
            cond = ((w >> 5) & 0x3FFF, 14)
        if cond:
            imm, bits = cond
            if imm & (1 << (bits - 1)):
                imm -= 1 << bits
            if not 0 <= off + 4 * imm < size:
                ext.append((off, ['CONDITIONAL EXIT!']))
        norm.append(w)
    return addr, size, words[0], fnv(norm), ext

if __name__ == '__main__':
    syms, read = parse(sys.argv[1])
    for name in sys.argv[2:]:
        if name not in syms:
            print('// missing', name)
            continue
        addr, size, first, h, ext = sig(syms, read, name)
        (second,) = struct.unpack('<I', read(addr + 4, 4))
        print(f'{name:24} addr={addr:#x} len={size:#x} head=[{first:#010x}, {second:#010x}] '
              f'hash={h:#018x} calls={ext}')
