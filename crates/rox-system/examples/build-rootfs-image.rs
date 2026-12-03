//! Build an ext4 disk image from an unpacked rootfs directory.
//!
//! Usage: `build-rootfs-image <rootfs-dir> <image> [size-mib]`
//!
//! This is the command behind `tools/system-rootfs.sh`; keeping it as an example means the
//! image layout used by the boot test is the same code the unit tests exercise.

use std::path::PathBuf;
use std::process::ExitCode;

use rox_system::rootfs::{Ext4ImageSpec, verify_ext4_image};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 || args.len() > 3 {
        eprintln!("usage: build-rootfs-image <rootfs-dir> <image> [size-mib]");
        return ExitCode::from(2);
    }
    let source = PathBuf::from(&args[0]);
    let dest = PathBuf::from(&args[1]);
    let mut spec = match Ext4ImageSpec::for_rootfs(&source) {
        Ok(spec) => spec,
        Err(error) => {
            eprintln!("build-rootfs-image: {error}");
            return ExitCode::FAILURE;
        }
    };
    if let Some(mib) = args.get(2) {
        match mib.parse::<u64>() {
            Ok(mib) if mib > 0 => spec.size_bytes = mib * 1024 * 1024,
            _ => {
                eprintln!("build-rootfs-image: invalid size {mib:?}");
                return ExitCode::from(2);
            }
        }
    }
    match spec.build(&dest) {
        Ok(image) => {
            let check = verify_ext4_image(&dest).expect("verify freshly built image");
            println!(
                "rootfs image: {} ({} MiB, ext4, block={}, blocks={}, inodes={}, uuid={})",
                image.path.display(),
                image.size_bytes / (1024 * 1024),
                image.block_size,
                image.blocks,
                image.inodes,
                check.uuid
            );
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("build-rootfs-image: {error}");
            ExitCode::FAILURE
        }
    }
}
