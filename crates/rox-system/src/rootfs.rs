//! Build a bootable ext4 image from an unpacked Alpine minirootfs.
//!
//! The image is produced by `mke2fs -d`, which copies a host directory into the filesystem
//! without root privileges and without a loop mount. That keeps the system-mode rootfs gate
//! cheap: `cargo xtask rootfs` fetches the minirootfs once, [`Ext4ImageSpec::build`] turns it
//! into a small ext4 disk, and the machine attaches that file to virtio-mmio slot 0.
//!
//! The generated filesystem deliberately avoids two recent ext4 features that older guest
//! kernels can reject (`metadata_csum_seed` and `orphan_file`) and uses a fixed UUID and hash
//! seed so two builds of the same input differ only in inode timestamps. All other modern
//! features (`extent`, `64bit`, `metadata_csum`, `dir_index`, `flex_bg`) are kept because
//! Linux 6.6's ext4 driver understands them.
//!
//! Root ownership: `mke2fs -d` copies the source tree's uid/gid. Build under `fakeroot` (the
//! `tools/system-rootfs.sh` script does) when the image should contain root-owned files;
//! otherwise files are owned by the invoking user, which is still readable and executable by
//! the guest's root and works for a shell boot.

use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Smallest image accepted by the builder.
pub const MIN_EXT4_IMAGE_SIZE: u64 = 16 * 1024 * 1024;
/// Default image size: enough for the 9 MiB minirootfs plus a journal and headroom.
pub const DEFAULT_EXT4_IMAGE_SIZE: u64 = 32 * 1024 * 1024;
/// Block size used for generated images.
pub const EXT4_BLOCK_SIZE: u32 = 4096;
/// Fixed UUID used by [`Ext4ImageSpec::for_rootfs`].
pub const DEFAULT_EXT4_UUID: &str = "7d1e4f52-0000-4000-8000-00000000a1ce";

const EXT4_SUPERBLOCK_OFFSET: u64 = 1024;
const EXT4_SUPERBLOCK_SIZE: usize = 1024;
const EXT4_MAGIC: u16 = 0xef53;
const EXT4_FEATURE_INCOMPAT_EXTENTS: u32 = 0x40;
const EXT4_FEATURE_INCOMPAT_64BIT: u32 = 0x80;
const EXT4_FEATURE_RO_COMPAT_METADATA_CSUM: u32 = 0x400;
const EXT4_FEATURE_RO_COMPAT_ORPHAN_FILE: u32 = 0x1000;

/// How to build one ext4 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ext4ImageSpec {
    /// Directory whose contents become `/` in the image.
    pub source: PathBuf,
    /// Total image size in bytes; must be a multiple of 4096 and at least
    /// [`MIN_EXT4_IMAGE_SIZE`].
    pub size_bytes: u64,
    /// Filesystem UUID written to the superblock (canonical 8-4-4-4-12 form).
    pub uuid: String,
}

impl Ext4ImageSpec {
    /// A spec for `source` with a size derived from the tree plus at least 8 MiB of headroom.
    pub fn for_rootfs(source: impl Into<PathBuf>) -> io::Result<Self> {
        let source = source.into();
        let used = directory_size(&source)?;
        let wanted = used
            .saturating_mul(2)
            .saturating_add(8 * 1024 * 1024)
            .max(DEFAULT_EXT4_IMAGE_SIZE);
        let size_bytes = wanted.div_ceil(1024 * 1024) * 1024 * 1024;
        Ok(Ext4ImageSpec {
            source,
            size_bytes,
            uuid: DEFAULT_EXT4_UUID.to_string(),
        })
    }

    /// Validate the fields the external `mke2fs` invocation depends on.
    pub fn validate(&self) -> io::Result<()> {
        if !self.source.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("rootfs directory not found: {}", self.source.display()),
            ));
        }
        if self.size_bytes < MIN_EXT4_IMAGE_SIZE
            || !self.size_bytes.is_multiple_of(u64::from(EXT4_BLOCK_SIZE))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "ext4 image size {} is below {MIN_EXT4_IMAGE_SIZE} or not 4096-byte aligned",
                    self.size_bytes
                ),
            ));
        }
        if self.uuid.len() != 36 || self.uuid.matches('-').count() != 4 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("invalid ext4 UUID {:?}", self.uuid),
            ));
        }
        Ok(())
    }

    /// Build the image at `dest` and verify its superblock.
    pub fn build(&self, dest: impl AsRef<Path>) -> io::Result<Ext4Image> {
        self.validate()?;
        let dest = dest.as_ref();
        if let Some(parent) = dest.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        if dest.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("image destination is a directory: {}", dest.display()),
            ));
        }
        let blocks = self.size_bytes / u64::from(EXT4_BLOCK_SIZE);
        let output = Command::new(mke2fs_program())
            .args([
                "-q",
                "-F",
                "-t",
                "ext4",
                "-b",
                "4096",
                "-I",
                "256",
                "-m",
                "1",
                "-L",
                "rox-rootfs",
                "-U",
                &self.uuid,
                "-O",
                "^metadata_csum_seed,^orphan_file",
                "-E",
                &format!("root_owner=0:0,hash_seed={}", self.uuid),
                "-d",
            ])
            .arg(&self.source)
            .arg(dest)
            .arg(blocks.to_string())
            .output()
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!("could not run mke2fs: {error} (install e2fsprogs)"),
                )
            })?;
        if !output.status.success() {
            let _ = fs::remove_file(dest);
            return Err(io::Error::other(format!(
                "mke2fs failed for {}: {}",
                dest.display(),
                String::from_utf8_lossy(&output.stderr).trim()
            )));
        }
        let mut image = match verify_ext4_image(dest) {
            Ok(image) => image,
            Err(error) => {
                let _ = fs::remove_file(dest);
                return Err(error);
            }
        };
        image.uuid = self.uuid.clone();
        Ok(image)
    }
}

/// Result of building or inspecting an ext4 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ext4Image {
    /// Image path.
    pub path: PathBuf,
    /// File length in bytes.
    pub size_bytes: u64,
    /// Filesystem block size in bytes.
    pub block_size: u32,
    /// Total filesystem blocks.
    pub blocks: u64,
    /// Total inodes.
    pub inodes: u32,
    /// Superblock UUID in canonical form.
    pub uuid: String,
}

/// Build `dest` from `source` with [`Ext4ImageSpec::for_rootfs`] defaults.
pub fn build_ext4_image(
    source: impl Into<PathBuf>,
    dest: impl AsRef<Path>,
) -> io::Result<Ext4Image> {
    Ext4ImageSpec::for_rootfs(source)?.build(dest)
}

/// Read and check the ext4 superblock of an existing image.
///
/// This is the cheap post-build check: magic, block size, extent/64-bit/csum features and
/// absence of the two features the builder removes. It does not walk the inode table.
pub fn verify_ext4_image(path: impl AsRef<Path>) -> io::Result<Ext4Image> {
    let path = path.as_ref();
    let size_bytes = fs::metadata(path)?.len();
    let mut file = File::open(path)?;
    file.seek(SeekFrom::Start(EXT4_SUPERBLOCK_OFFSET))?;
    let mut sb = [0u8; EXT4_SUPERBLOCK_SIZE];
    file.read_exact(&mut sb)?;
    if u16::from_le_bytes(sb[0x38..0x3a].try_into().unwrap()) != EXT4_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{} does not contain an ext2/3/4 superblock", path.display()),
        ));
    }
    let log_block_size = u32::from_le_bytes(sb[0x18..0x1c].try_into().unwrap());
    if log_block_size > 6 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported ext4 block size log {log_block_size}"),
        ));
    }
    let block_size = 1024u32 << log_block_size;
    let inodes = u32::from_le_bytes(sb[0x00..0x04].try_into().unwrap());
    let blocks_lo = u32::from_le_bytes(sb[0x04..0x08].try_into().unwrap()) as u64;
    let feature_incompat = u32::from_le_bytes(sb[0x60..0x64].try_into().unwrap());
    let feature_ro_compat = u32::from_le_bytes(sb[0x64..0x68].try_into().unwrap());
    let blocks_hi = u32::from_le_bytes(sb[0x150..0x154].try_into().unwrap()) as u64;
    let blocks = if feature_incompat & EXT4_FEATURE_INCOMPAT_64BIT != 0 {
        blocks_lo | (blocks_hi << 32)
    } else {
        blocks_lo
    };
    if feature_incompat & EXT4_FEATURE_INCOMPAT_EXTENTS == 0
        || feature_incompat & EXT4_FEATURE_INCOMPAT_64BIT == 0
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ext4 image is missing the extent or 64-bit feature",
        ));
    }
    if feature_ro_compat & EXT4_FEATURE_RO_COMPAT_METADATA_CSUM == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ext4 image is missing metadata_csum",
        ));
    }
    if feature_ro_compat & EXT4_FEATURE_RO_COMPAT_ORPHAN_FILE != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "ext4 image unexpectedly has orphan_file",
        ));
    }
    let uuid = format_uuid(&sb[0x68..0x78]);
    Ok(Ext4Image {
        path: path.to_path_buf(),
        size_bytes,
        block_size,
        blocks,
        inodes,
        uuid,
    })
}

/// Sum of regular-file sizes and symlink target lengths below `root`.
///
/// Block allocation, inode tables and the journal are not counted; callers add headroom.
pub fn directory_size(root: impl AsRef<Path>) -> io::Result<u64> {
    fn walk(path: &Path, total: &mut u64) -> io::Result<()> {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            // `DirEntry::metadata` follows symlinks; use `symlink_metadata` so a link is
            // measured by its target string and never walked into.
            let meta = fs::symlink_metadata(entry.path())?;
            let file_type = meta.file_type();
            if file_type.is_dir() {
                walk(&entry.path(), total)?;
            } else if file_type.is_file() {
                *total = total.saturating_add(meta.len());
            } else if file_type.is_symlink() {
                *total =
                    total.saturating_add(fs::read_link(entry.path())?.as_os_str().len() as u64);
            }
        }
        Ok(())
    }
    let mut total = 0;
    walk(root.as_ref(), &mut total)?;
    Ok(total)
}

fn mke2fs_program() -> PathBuf {
    if let Some(path) = std::env::var_os("MKE2FS") {
        return PathBuf::from(path);
    }
    for candidate in [
        "/usr/sbin/mke2fs",
        "/sbin/mke2fs",
        "/usr/bin/mke2fs",
        "/bin/mke2fs",
    ] {
        let path = Path::new(candidate);
        if path.is_file() {
            return path.to_path_buf();
        }
    }
    PathBuf::from("mke2fs")
}

fn format_uuid(bytes: &[u8]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}-{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}",
        bytes[0],
        bytes[1],
        bytes[2],
        bytes[3],
        bytes[4],
        bytes[5],
        bytes[6],
        bytes[7],
        bytes[8],
        bytes[9],
        bytes[10],
        bytes[11],
        bytes[12],
        bytes[13],
        bytes[14],
        bytes[15]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rox-rootfs-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn mke2fs_available() -> bool {
        Command::new(mke2fs_program())
            .arg("-V")
            .output()
            .is_ok_and(|output| output.status.success())
    }

    #[test]
    fn size_has_a_minimum_and_headroom() {
        let dir = temp_dir("size");
        fs::write(dir.join("blob"), vec![0u8; 6 * 1024 * 1024]).unwrap();
        let spec = Ext4ImageSpec::for_rootfs(&dir).unwrap();
        assert!(spec.size_bytes >= DEFAULT_EXT4_IMAGE_SIZE);
        assert!(spec.size_bytes >= 6 * 1024 * 1024 * 2 + 8 * 1024 * 1024);
        assert_eq!(spec.size_bytes % (1024 * 1024), 0);
        assert_eq!(spec.uuid, DEFAULT_EXT4_UUID);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_specs_are_rejected() {
        let dir = temp_dir("invalid");
        let mut spec = Ext4ImageSpec::for_rootfs(&dir).unwrap();
        spec.size_bytes = 4096;
        assert!(spec.validate().is_err());
        spec.size_bytes = MIN_EXT4_IMAGE_SIZE;
        spec.uuid = "not-a-uuid".into();
        assert!(spec.validate().is_err());
        spec.uuid = DEFAULT_EXT4_UUID.into();
        assert!(spec.validate().is_ok());
        spec.source = dir.join("missing");
        assert!(spec.validate().is_err());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn builds_and_verifies_a_small_ext4_image() {
        if !mke2fs_available() {
            eprintln!("skipping builds_and_verifies_a_small_ext4_image: mke2fs missing");
            return;
        }
        let dir = temp_dir("build");
        let source = dir.join("root");
        fs::create_dir_all(source.join("etc")).unwrap();
        fs::create_dir_all(source.join("bin")).unwrap();
        fs::write(source.join("etc/alpine-release"), b"3.20.9\n").unwrap();
        fs::write(source.join("bin/busybox"), b"busybox").unwrap();
        std::os::unix::fs::symlink("busybox", source.join("bin/sh")).unwrap();
        let spec = Ext4ImageSpec::for_rootfs(&source).unwrap();
        let dest = dir.join("rootfs.ext4");
        let image = spec.build(&dest).unwrap();
        assert_eq!(image.path, dest);
        assert_eq!(image.block_size, EXT4_BLOCK_SIZE);
        assert_eq!(image.blocks * u64::from(image.block_size), spec.size_bytes);
        assert_eq!(image.uuid, DEFAULT_EXT4_UUID);
        assert!(image.inodes > 16);
        assert_eq!(image.size_bytes, spec.size_bytes);
        // The superblock backup at the start of group 1 is at block 1 for 4 KiB blocks.
        let image_bytes = fs::read(&dest).unwrap();
        assert_eq!(
            u16::from_le_bytes(image_bytes[1024 + 0x38..1024 + 0x3a].try_into().unwrap()),
            EXT4_MAGIC
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn directory_size_counts_files_and_links() {
        let dir = temp_dir("walk");
        fs::create_dir_all(dir.join("a/b")).unwrap();
        fs::write(dir.join("a/file"), b"1234").unwrap();
        fs::write(dir.join("a/b/file"), b"123456").unwrap();
        std::os::unix::fs::symlink("target", dir.join("link")).unwrap();
        assert_eq!(directory_size(&dir).unwrap(), 4 + 6 + 6);
        let _ = fs::remove_dir_all(dir);
    }
}
