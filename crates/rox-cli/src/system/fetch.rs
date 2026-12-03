//! `rox system --alpine`: the pinned Alpine Linux virt kernel and initramfs.
//!
//! The same files tools/fetch-system-images.sh pins (Alpine 3.20.9 netboot, kernel
//! 6.6.134-0-virt), downloaded once with curl, checked against their SHA-256 and cached under
//! `$XDG_CACHE_HOME/rox/system` (default `~/.cache/rox/system`). The EFI zboot `vmlinuz-virt` is
//! unpacked to a raw `Image` at download time, so later boots read it directly.
//! `ROX_SYSTEM_IMAGES_URL` replaces the download base (a mirror holding `vmlinuz-virt` and
//! `initramfs-virt`).

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::Command;

const VERSION: &str = "3.20.9";
const BASE_URL: &str = "https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/aarch64/netboot";
const VMLINUZ_SHA256: &str = "573d0eb4713fc7b631e7242a95fa9d048c60365993658b24d5106a69d0a0e7f2";
const INITRAMFS_SHA256: &str = "90f5159c2cbf81b5d6ad7b14a314815589a7077d0e8fa4e8aa0403c3fef458ae";
const IMAGE_SHA256: &str = "f8fbdc03e49084b03518c35f13c7a1295a8f7d5bc5ac47f8af1ee4b9f061fa1f";
const IMAGE_SIZE: u64 = 34_406_400;
const INITRAMFS_SIZE: u64 = 8_791_628;

/// The cached boot files.
pub(crate) struct AlpineFiles {
    pub(crate) kernel: PathBuf,
    pub(crate) initrd: PathBuf,
}

/// The cache directory for system images.
pub(crate) fn cache_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|v| !v.is_empty())
                .map(|h| PathBuf::from(h).join(".cache"))
        })?;
    Some(base.join("rox").join("system"))
}

fn size_is(path: &Path, size: u64) -> bool {
    std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() == size)
}

/// The cached Alpine files, if present (no download).
pub(crate) fn alpine_cached() -> Option<AlpineFiles> {
    let dir = cache_dir()?.join(format!("alpine-{VERSION}"));
    let files = AlpineFiles {
        kernel: dir.join("Image"),
        initrd: dir.join("initramfs-virt"),
    };
    (size_is(&files.kernel, IMAGE_SIZE) && size_is(&files.initrd, INITRAMFS_SIZE)).then_some(files)
}

/// The Alpine files, downloading them on first use.
pub(crate) fn alpine() -> Result<AlpineFiles, String> {
    if let Some(files) = alpine_cached() {
        return Ok(files);
    }
    let dir = cache_dir()
        .ok_or("cannot find a cache directory (set HOME or XDG_CACHE_HOME)")?
        .join(format!("alpine-{VERSION}"));
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let base = std::env::var("ROX_SYSTEM_IMAGES_URL")
        .ok()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| BASE_URL.to_string());
    let base = base.trim_end_matches('/');
    eprintln!(
        "rox: downloading Alpine {VERSION} (linux-virt kernel + initramfs, 18 MB) into {}",
        dir.display()
    );
    let vmlinuz = download(&format!("{base}/vmlinuz-virt"), &dir, VMLINUZ_SHA256)?;
    let initrd = download(&format!("{base}/initramfs-virt"), &dir, INITRAMFS_SHA256)?;
    let packed = std::fs::read(&vmlinuz).map_err(|e| format!("{}: {e}", vmlinuz.display()))?;
    let image = match rox_system::kernel::prepare_kernel(packed) {
        Ok(rox_system::kernel::KernelImage::Image { bytes, .. }) => bytes,
        Ok(_) => return Err("vmlinuz-virt is not a Linux Image".into()),
        Err(e) => return Err(format!("vmlinuz-virt: {e}")),
    };
    if sha256_hex(&image) != IMAGE_SHA256 {
        return Err("the Image unpacked from vmlinuz-virt has the wrong checksum".into());
    }
    let kernel = dir.join("Image");
    write_atomic(&kernel, &image)?;
    let _ = std::fs::remove_file(&vmlinuz);
    eprintln!("rox: Alpine {VERSION} ready");
    Ok(AlpineFiles { kernel, initrd })
}

/// Pinned EDK2 aarch64 firmware: QEMU 9.2.0's `pc-bios/edk2-aarch64-code.fd` (ArmVirtQemu).
const EDK2_URL: &str = "https://github.com/qemu/qemu/raw/v9.2.0/pc-bios/edk2-aarch64-code.fd.bz2";
const EDK2_BZ2_SHA256: &str = "c023444108b7a132fdebf70c4765cd2dd9af2a9ff7d001a743aaabe87c20a458";
const EDK2_SHA256: &str = "47765fe344818cbc464b1c14ae658fb4b854f5c2ceffa982411731eb4865594d";
const EDK2_SIZE: u64 = 64 << 20;

/// The pinned EDK2 firmware, downloading and unpacking it on first use
/// (`~/.cache/rox/system/edk2/edk2-aarch64-code.fd`).
pub(crate) fn edk2() -> Result<PathBuf, String> {
    let dir = cache_dir()
        .ok_or("cannot find a cache directory (set HOME or XDG_CACHE_HOME)")?
        .join("edk2");
    let code = dir.join("edk2-aarch64-code.fd");
    if size_is(&code, EDK2_SIZE) {
        return Ok(code);
    }
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    eprintln!(
        "rox: downloading EDK2 aarch64 firmware (QEMU 9.2.0 build, 1.5 MB) into {}",
        dir.display()
    );
    let packed = download(EDK2_URL, &dir, EDK2_BZ2_SHA256)?;
    let output = Command::new("bzip2")
        .arg("-dc")
        .arg(&packed)
        .output()
        .map_err(|e| format!("cannot run bzip2: {e}"))?;
    if !output.status.success() || sha256_hex(&output.stdout) != EDK2_SHA256 {
        return Err("unpacking the EDK2 firmware failed or gave the wrong checksum".into());
    }
    write_atomic(&code, &output.stdout)?;
    let _ = std::fs::remove_file(&packed);
    Ok(code)
}

fn write_atomic(path: &Path, data: &[u8]) -> Result<(), String> {
    let tmp = path.with_extension(format!("part{}", std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// Download `url` into `dir` with curl and verify it.
fn download(url: &str, dir: &Path, sha256: &str) -> Result<PathBuf, String> {
    let name = url.rsplit('/').next().unwrap_or("download");
    let dest = dir.join(name);
    let tmp = dir.join(format!("{name}.part{}", std::process::id()));
    let status = Command::new("curl")
        .args([
            "-fL",
            "--retry",
            "3",
            "--connect-timeout",
            "20",
            "--max-time",
            "600",
        ])
        .arg(if std::io::stderr().is_terminal() {
            "--progress-bar"
        } else {
            "-sS"
        })
        .arg("-o")
        .arg(&tmp)
        .arg(url)
        .status()
        .map_err(|e| format!("cannot run curl: {e} (install curl, or download {url} yourself)"))?;
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("downloading {url} failed ({status})"));
    }
    let data = std::fs::read(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let actual = sha256_hex(&data);
    if actual != sha256 {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "{url}: checksum mismatch (expected {sha256}, got {actual})"
        ));
    }
    std::fs::rename(&tmp, &dest).map_err(|e| format!("{}: {e}", dest.display()))?;
    Ok(dest)
}

/// SHA-256 (FIPS 180-4) of `data` as lowercase hex.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut tail = data[data.len() - data.len() % 64..].to_vec();
    tail.push(0x80);
    while tail.len() % 64 != 56 {
        tail.push(0);
    }
    tail.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    let full = &data[..data.len() - data.len() % 64];
    for block in full.chunks_exact(64).chain(tail.chunks_exact(64)) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(word.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::sha256_hex;

    #[test]
    fn sha256_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let long = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&long),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        let block = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        assert_eq!(
            sha256_hex(block),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
