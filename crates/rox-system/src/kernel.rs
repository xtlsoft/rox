//! Kernel image formats accepted by the `rox system` front end.
//!
//! [`Machine::boot_image`](crate::Machine::boot_image) takes a raw arm64 `Image`. Distributions
//! often ship the kernel in another wrapper, so [`prepare_kernel`] normalises the common ones
//! into the raw `Image` bytes and reports anything else with an actionable message:
//!
//! | Input | Recognised by | Result |
//! |-------|---------------|--------|
//! | raw arm64 `Image` (also PE/EFI-stub Images) | `ARMd` magic at 0x38 | used as is |
//! | `Image.gz` | gzip magic `1f 8b` | inflated, must contain an `Image` |
//! | EFI zboot (`vmlinuz` of Alpine, Fedora, Debian 12+) | `MZ` + `zimg`, compression `gzip` | payload inflated |
//! | AArch64 ELF | `\x7fELF`, `e_machine == EM_AARCH64` | [`KernelImage::Elf`] (bare-metal payloads) |
//!
//! The decompressor is a small self-contained RFC 1951 inflater (the workspace has no external
//! compression dependency); it inflates the 34 MiB Alpine kernel in well under a second.

use std::fmt;

/// A kernel ready to load.
#[derive(Debug)]
pub enum KernelImage {
    /// A raw arm64 Linux `Image` (possibly decompressed from a wrapper).
    Image {
        /// The `Image` bytes.
        bytes: Vec<u8>,
        /// The wrapper it came out of, for diagnostics.
        source: KernelFormat,
    },
    /// An AArch64 ELF executable (a bare-metal payload linked at physical addresses).
    Elf(Vec<u8>),
}

/// The container a kernel was found in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelFormat {
    /// A raw `Image`.
    Raw,
    /// A gzip stream (`Image.gz`).
    Gzip,
    /// An EFI zboot container with a gzip payload.
    Zboot,
}

impl fmt::Display for KernelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            KernelFormat::Raw => "raw Image",
            KernelFormat::Gzip => "gzip-compressed Image",
            KernelFormat::Zboot => "EFI zboot Image",
        })
    }
}

/// Why a file is not a bootable kernel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelError(pub String);

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KernelError {}

fn err(message: impl Into<String>) -> KernelError {
    KernelError(message.into())
}

/// Whether `bytes` carry the arm64 `Image` header magic.
fn is_arm64_image(bytes: &[u8]) -> bool {
    bytes.len() >= 64 && &bytes[0x38..0x3c] == b"ARMd"
}

/// Recognise and unwrap a kernel file.
pub fn prepare_kernel(bytes: Vec<u8>) -> Result<KernelImage, KernelError> {
    if bytes.len() < 64 {
        return Err(err(format!(
            "file is too small to be a kernel ({} bytes)",
            bytes.len()
        )));
    }
    if is_arm64_image(&bytes) {
        return Ok(KernelImage::Image {
            bytes,
            source: KernelFormat::Raw,
        });
    }
    if bytes[0] == 0x1f && bytes[1] == 0x8b {
        let inner = gunzip(&bytes).map_err(|e| err(format!("gzip data is corrupt: {e}")))?;
        return image_from(inner, KernelFormat::Gzip);
    }
    if &bytes[0..2] == b"MZ" && &bytes[4..8] == b"zimg" {
        let offset = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let size = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let kind = &bytes[0x18..0x20];
        let kind = String::from_utf8_lossy(kind)
            .trim_end_matches('\0')
            .to_string();
        if kind != "gzip" {
            return Err(err(format!(
                "EFI zboot kernel compressed with {kind:?}; only gzip is supported \
                 (decompress it to a raw Image first)"
            )));
        }
        let end = offset
            .checked_add(size)
            .filter(|&end| end <= bytes.len())
            .ok_or_else(|| err("EFI zboot payload lies outside the file"))?;
        let inner = gunzip(&bytes[offset..end])
            .map_err(|e| err(format!("EFI zboot gzip payload is corrupt: {e}")))?;
        return image_from(inner, KernelFormat::Zboot);
    }
    if &bytes[0..4] == b"\x7fELF" {
        let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        if machine != 183 {
            return Err(err(format!(
                "ELF file for machine {machine}, not AArch64 (183)"
            )));
        }
        let entry = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        if entry >= 0xffff_0000_0000_0000 {
            return Err(err(
                "this is a Linux vmlinux ELF (linked at a kernel virtual address); boot the \
                 arm64 Image instead (arch/arm64/boot/Image or Image.gz)",
            ));
        }
        return Ok(KernelImage::Elf(bytes));
    }
    if bytes.starts_with(b"MZ") {
        return Err(err(
            "PE/EFI file without an arm64 Image header (an EFI application, not a kernel)",
        ));
    }
    let hint = if bytes.starts_with(&[0xfd, b'7', b'z', b'X', b'Z']) {
        " (xz-compressed: run `xz -d` first)"
    } else if bytes.starts_with(&[0x28, 0xb5, 0x2f, 0xfd]) {
        " (zstd-compressed: run `zstd -d` first)"
    } else if bytes.starts_with(b"\x89\x4c\x5a\x4f") || bytes.starts_with(b"BZh") {
        " (lzo/bzip2-compressed: decompress it first)"
    } else if bytes.starts_with(b"070701") || bytes.starts_with(b"070702") {
        " (this is a cpio archive: pass it with --initrd)"
    } else {
        ""
    };
    Err(err(format!(
        "not an arm64 Linux kernel: no Image header (ARMd magic), gzip, EFI zboot or ELF \
         signature{hint}"
    )))
}

fn image_from(inner: Vec<u8>, source: KernelFormat) -> Result<KernelImage, KernelError> {
    if is_arm64_image(&inner) {
        Ok(KernelImage::Image {
            bytes: inner,
            source,
        })
    } else {
        Err(err(format!(
            "the {source} decompressed, but the result is not an arm64 Image"
        )))
    }
}

/// Inflate a gzip member (RFC 1952). Trailing bytes after the first member are ignored.
pub fn gunzip(data: &[u8]) -> Result<Vec<u8>, &'static str> {
    if data.len() < 18 || data[0] != 0x1f || data[1] != 0x8b {
        return Err("missing gzip header");
    }
    if data[2] != 8 {
        return Err("unknown compression method");
    }
    let flags = data[3];
    let mut pos = 10usize;
    if flags & 0x04 != 0 {
        let xlen = usize::from(u16::from_le_bytes([
            *data.get(pos).ok_or("truncated")?,
            *data.get(pos + 1).ok_or("truncated")?,
        ]));
        pos += 2 + xlen;
    }
    for bit in [0x08u8, 0x10] {
        if flags & bit != 0 {
            while *data.get(pos).ok_or("truncated")? != 0 {
                pos += 1;
            }
            pos += 1;
        }
    }
    if flags & 0x02 != 0 {
        pos += 2;
    }
    let hint = if data.len() >= 4 {
        u32::from_le_bytes(data[data.len() - 4..].try_into().unwrap()) as usize
    } else {
        0
    };
    let (out, used) = inflate(data.get(pos..).ok_or("truncated")?, hint)?;
    let trailer = pos + used;
    if let Some(t) = data.get(trailer..trailer + 8) {
        let crc = u32::from_le_bytes(t[0..4].try_into().unwrap());
        let size = u32::from_le_bytes(t[4..8].try_into().unwrap());
        if size != out.len() as u32 {
            return Err("length mismatch");
        }
        if crc != crc32(&out) {
            return Err("CRC mismatch");
        }
    } else {
        return Err("truncated trailer");
    }
    Ok(out)
}

/// CRC-32 (IEEE, reflected) as used by gzip.
pub fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[[u32; 256]; 8]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut t = [[0u32; 256]; 8];
        for i in 0..256u32 {
            let mut c = i;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xedb8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            t[0][i as usize] = c;
        }
        for i in 0..256 {
            for k in 1..8 {
                let prev = t[k - 1][i];
                t[k][i] = (prev >> 8) ^ t[0][(prev & 0xff) as usize];
            }
        }
        t
    });
    let mut crc = !0u32;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let lo = u32::from_le_bytes(c[0..4].try_into().unwrap()) ^ crc;
        let hi = u32::from_le_bytes(c[4..8].try_into().unwrap());
        crc = table[7][(lo & 0xff) as usize]
            ^ table[6][((lo >> 8) & 0xff) as usize]
            ^ table[5][((lo >> 16) & 0xff) as usize]
            ^ table[4][(lo >> 24) as usize]
            ^ table[3][(hi & 0xff) as usize]
            ^ table[2][((hi >> 8) & 0xff) as usize]
            ^ table[1][((hi >> 16) & 0xff) as usize]
            ^ table[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc >> 8) ^ table[0][((crc ^ u32::from(b)) & 0xff) as usize];
    }
    !crc
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    count: u32,
}

impl Bits<'_> {
    #[inline]
    fn refill(&mut self) {
        while self.count <= 56 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            // Reading past the end yields zeros; `overrun` reports it.
            self.pos += 1;
            self.buf |= u64::from(byte) << self.count;
            self.count += 8;
        }
    }

    #[inline]
    fn bits(&mut self, n: u32) -> u32 {
        if n == 0 {
            return 0;
        }
        if self.count < n {
            self.refill();
        }
        let value = (self.buf & ((1u64 << n) - 1)) as u32;
        self.buf >>= n;
        self.count -= n;
        value
    }

    /// Bytes consumed, rounded up to whole bytes.
    fn consumed(&self) -> usize {
        self.pos - (self.count / 8) as usize
    }

    fn overrun(&self) -> bool {
        self.consumed() > self.data.len()
    }

    fn align(&mut self) {
        let drop = self.count % 8;
        self.bits(drop);
    }
}

/// A canonical Huffman decoding table: `fast[peek(FAST_BITS)]` is `(symbol << 4) | length`
/// for codes up to FAST_BITS long; longer codes walk the per-length counts.
struct Huffman {
    fast: Vec<u16>,
    counts: [u16; 16],
    symbols: Vec<u16>,
}

const FAST_BITS: u32 = 10;

impl Huffman {
    fn new(lengths: &[u8]) -> Result<Huffman, &'static str> {
        let mut counts = [0u16; 16];
        for &l in lengths {
            counts[usize::from(l)] += 1;
        }
        counts[0] = 0;
        let mut offsets = [0u16; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + counts[i - 1];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (sym, &l) in lengths.iter().enumerate() {
            if l != 0 {
                symbols[usize::from(offsets[usize::from(l)])] = sym as u16;
                offsets[usize::from(l)] += 1;
            }
        }
        // Fast table: assign canonical codes and fill bit-reversed slots.
        let mut fast = vec![0u16; 1 << FAST_BITS];
        let mut code = 0u32;
        let mut next = [0u32; 16];
        for len in 1..16 {
            code = (code + u32::from(counts[len - 1])) << 1;
            next[len] = code;
        }
        for (sym, &l) in lengths.iter().enumerate() {
            let l = u32::from(l);
            if l == 0 || l > FAST_BITS {
                continue;
            }
            let c = next[l as usize];
            next[l as usize] += 1;
            let rev = c.reverse_bits() >> (32 - l);
            let mut slot = rev;
            while slot < (1 << FAST_BITS) {
                fast[slot as usize] = ((sym as u16) << 4) | l as u16;
                slot += 1 << l;
            }
        }
        Ok(Huffman {
            fast,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, &'static str> {
        if bits.count < 15 {
            bits.refill();
        }
        let entry = self.fast[(bits.buf & ((1 << FAST_BITS) - 1)) as usize];
        if entry != 0 {
            let len = u32::from(entry & 0xf);
            bits.buf >>= len;
            bits.count -= len;
            return Ok(entry >> 4);
        }
        // Slow path: canonical decode bit by bit (puff-style).
        let mut code: i32 = 0;
        let mut first: i32 = 0;
        let mut index: i32 = 0;
        for len in 1..16 {
            code |= bits.bits(1) as i32;
            let count = i32::from(self.counts[len]);
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first += count;
            first <<= 1;
            code <<= 1;
        }
        Err("invalid Huffman code")
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

/// Inflate a raw DEFLATE stream. Returns the output and the number of input bytes consumed.
pub fn inflate(data: &[u8], size_hint: usize) -> Result<(Vec<u8>, usize), &'static str> {
    let mut out: Vec<u8> = Vec::with_capacity(size_hint.min(1 << 30));
    let mut bits = Bits {
        data,
        pos: 0,
        buf: 0,
        count: 0,
    };
    loop {
        let last = bits.bits(1);
        let kind = bits.bits(2);
        match kind {
            0 => {
                bits.align();
                let len = bits.bits(16) as usize;
                let nlen = bits.bits(16) as usize;
                if len != !nlen & 0xffff {
                    return Err("stored block length mismatch");
                }
                for _ in 0..len {
                    out.push(bits.bits(8) as u8);
                }
            }
            1 | 2 => {
                let (lit, dist) = if kind == 1 {
                    let mut l = [0u8; 288];
                    l[..144].fill(8);
                    l[144..256].fill(9);
                    l[256..280].fill(7);
                    l[280..].fill(8);
                    (Huffman::new(&l)?, Huffman::new(&[5u8; 30])?)
                } else {
                    let hlit = bits.bits(5) as usize + 257;
                    let hdist = bits.bits(5) as usize + 1;
                    let hclen = bits.bits(4) as usize + 4;
                    const ORDER: [usize; 19] = [
                        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
                    ];
                    let mut cl = [0u8; 19];
                    for &i in ORDER.iter().take(hclen) {
                        cl[i] = bits.bits(3) as u8;
                    }
                    let clh = Huffman::new(&cl)?;
                    let mut lengths = vec![0u8; hlit + hdist];
                    let mut i = 0;
                    while i < lengths.len() {
                        let sym = clh.decode(&mut bits)?;
                        let (value, repeat) = match sym {
                            0..=15 => (sym as u8, 1),
                            16 => {
                                if i == 0 {
                                    return Err("repeat with no previous length");
                                }
                                (lengths[i - 1], 3 + bits.bits(2) as usize)
                            }
                            17 => (0, 3 + bits.bits(3) as usize),
                            _ => (0, 11 + bits.bits(7) as usize),
                        };
                        if i + repeat > lengths.len() {
                            return Err("code lengths overflow");
                        }
                        lengths[i..i + repeat].fill(value);
                        i += repeat;
                    }
                    (
                        Huffman::new(&lengths[..hlit])?,
                        Huffman::new(&lengths[hlit..])?,
                    )
                };
                loop {
                    let sym = lit.decode(&mut bits)?;
                    if sym < 256 {
                        out.push(sym as u8);
                    } else if sym == 256 {
                        break;
                    } else {
                        let i = usize::from(sym - 257);
                        if i >= 29 {
                            return Err("bad length symbol");
                        }
                        let len =
                            usize::from(LEN_BASE[i]) + bits.bits(u32::from(LEN_EXTRA[i])) as usize;
                        let d = usize::from(dist.decode(&mut bits)?);
                        if d >= 30 {
                            return Err("bad distance symbol");
                        }
                        let distance = usize::from(DIST_BASE[d])
                            + bits.bits(u32::from(DIST_EXTRA[d])) as usize;
                        if distance > out.len() {
                            return Err("distance before start of output");
                        }
                        let start = out.len() - distance;
                        if distance >= len {
                            out.extend_from_within(start..start + len);
                        } else {
                            for k in 0..len {
                                let b = out[start + k];
                                out.push(b);
                            }
                        }
                    }
                    if bits.overrun() {
                        return Err("truncated deflate stream");
                    }
                }
            }
            _ => return Err("reserved block type"),
        }
        if bits.overrun() {
            return Err("truncated deflate stream");
        }
        if last == 1 {
            break;
        }
    }
    bits.align();
    Ok((out, bits.consumed()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `printf 'hello hello hello hello\n' | gzip -9n | xxd -i`
    const HELLO_GZ: &[u8] = &[
        0x1f, 0x8b, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x03, 0xcb, 0x48, 0xcd, 0xc9, 0xc9,
        0x57, 0xc8, 0x40, 0x27, 0xb9, 0x00, 0x00, 0x88, 0x59, 0x0b, 0x18, 0x00, 0x00, 0x00,
    ];

    #[test]
    fn crc32_known_value() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        assert_eq!(crc32(b""), 0);
    }

    #[test]
    fn gunzip_fixed_huffman() {
        assert_eq!(gunzip(HELLO_GZ).unwrap(), b"hello hello hello hello\n");
    }

    #[test]
    fn gunzip_rejects_corruption() {
        let mut bad = HELLO_GZ.to_vec();
        let n = bad.len();
        bad[n - 8] ^= 1;
        assert!(gunzip(&bad).is_err());
        assert!(gunzip(&HELLO_GZ[..12]).is_err());
    }

    /// Round-trip through the host's gzip (dynamic Huffman, stored blocks, long matches).
    #[test]
    fn gunzip_matches_host_gzip() {
        let Ok(dir) = std::env::var("CARGO_TARGET_TMPDIR").or_else(|_| {
            std::env::var("TMPDIR").map(|t| format!("{t}/rox-gunzip-{}", std::process::id()))
        }) else {
            return;
        };
        let _ = std::fs::create_dir_all(&dir);
        let mut payload = Vec::new();
        let mut x = 0x1234_5678u32;
        for i in 0..300_000u32 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            // Mix compressible text and incompressible noise.
            if (i / 4096) % 3 == 0 {
                payload.push((x & 0xff) as u8);
            } else {
                payload.extend_from_slice(format!("line {} ", i % 97).as_bytes());
            }
        }
        for level in ["-1", "-9"] {
            let path = format!("{dir}/payload{level}");
            std::fs::write(&path, &payload).unwrap();
            let Ok(status) = std::process::Command::new("gzip")
                .args(["-f", "-n", level, &path])
                .status()
            else {
                return;
            };
            assert!(status.success());
            let gz = std::fs::read(format!("{path}.gz")).unwrap();
            assert_eq!(gunzip(&gz).unwrap(), payload, "gzip {level}");
            let _ = std::fs::remove_file(format!("{path}.gz"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_kernel_explains_unknown_formats() {
        let mut xz = vec![0xfd, b'7', b'z', b'X', b'Z', 0];
        xz.resize(128, 0);
        let e = prepare_kernel(xz).unwrap_err();
        assert!(e.0.contains("xz"), "{e}");
        let e = prepare_kernel(vec![0; 10]).unwrap_err();
        assert!(e.0.contains("too small"), "{e}");
        let mut cpio = b"070701".to_vec();
        cpio.resize(128, b'0');
        assert!(prepare_kernel(cpio).unwrap_err().0.contains("--initrd"));
    }

    #[test]
    fn prepare_kernel_unwraps_gzip_and_zboot() {
        let mut image = vec![0u8; 4096];
        image[0x38..0x3c].copy_from_slice(b"ARMd");
        image[100] = 0x42;
        // A stored-block gzip of `image` (no compression needed for the format test).
        let mut gz = vec![0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 3];
        gz.push(1); // final stored block
        let len = image.len() as u16;
        gz.extend_from_slice(&len.to_le_bytes());
        gz.extend_from_slice(&(!len).to_le_bytes());
        gz.extend_from_slice(&image);
        gz.extend_from_slice(&crc32(&image).to_le_bytes());
        gz.extend_from_slice(&(image.len() as u32).to_le_bytes());
        match prepare_kernel(gz.clone()).unwrap() {
            KernelImage::Image { bytes, source } => {
                assert_eq!(bytes, image);
                assert_eq!(source, KernelFormat::Gzip);
            }
            other => panic!("{other:?}"),
        }
        let mut zboot = vec![0u8; 0x40];
        zboot[0..2].copy_from_slice(b"MZ");
        zboot[4..8].copy_from_slice(b"zimg");
        zboot[8..12].copy_from_slice(&0x40u32.to_le_bytes());
        zboot[12..16].copy_from_slice(&(gz.len() as u32).to_le_bytes());
        zboot[0x18..0x1c].copy_from_slice(b"gzip");
        zboot.extend_from_slice(&gz);
        zboot.extend_from_slice(&[0; 64]);
        match prepare_kernel(zboot).unwrap() {
            KernelImage::Image { bytes, source } => {
                assert_eq!(bytes, image);
                assert_eq!(source, KernelFormat::Zboot);
            }
            other => panic!("{other:?}"),
        }
    }
}
