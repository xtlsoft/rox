#!/usr/bin/env python3
"""Minimal RFB client: type text (and optionally click) into a rox --display vnc guest.

Usage: vnc-type.py PORT TEXT...   (each TEXT argument is typed followed by Return)
"""
import socket
import struct
import sys
import os
import time

HOLD = float(os.environ.get("VNC_HOLD", "0"))


def main():
    port = int(sys.argv[1])
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    assert s.recv(12).startswith(b"RFB ")
    s.sendall(b"RFB 003.008\n")
    n = s.recv(1)[0]
    s.recv(n)
    s.sendall(b"\x01")
    assert struct.unpack(">I", s.recv(4))[0] == 0
    s.sendall(b"\x01")
    head = s.recv(24)
    s.recv(struct.unpack(">I", head[20:24])[0])

    def key(sym, down):
        s.sendall(struct.pack(">BBxxI", 4, down, sym))

    for text in sys.argv[2:]:
        for ch in text:
            sym = ord(ch)
            shift = ch.isupper() or ch in '~!@#$%^&*()_+{}|:"<>?'
            if shift:
                key(0xFFE1, 1)
            key(sym, 1)
            time.sleep(HOLD)
            key(sym, 0)
            if shift:
                key(0xFFE1, 0)
            time.sleep(0.05)
        key(0xFF0D, 1)
        time.sleep(0.05)
        key(0xFF0D, 0)
        time.sleep(1)
    # Move the pointer and click once (exercises the USB tablet).
    s.sendall(struct.pack(">BBHH", 5, 1, 100, 100))
    s.sendall(struct.pack(">BBHH", 5, 0, 100, 100))
    time.sleep(0.5)
    s.close()


if __name__ == "__main__":
    main()
