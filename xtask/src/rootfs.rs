//! Fetch and unpack a guest rootfs for userspace testing.
//!
//! The default is Alpine's aarch64 minirootfs (musl + busybox), which is small and exercises
//! the dynamic loader, syscalls and a real shell without needing debootstrap.

use std::fs;
use std::path::Path;
use std::process::Command;

use crate::workspace_root;

const URL: &str = "https://dl-cdn.alpinelinux.org/alpine/v3.20/releases/aarch64/alpine-minirootfs-3.20.9-aarch64.tar.gz";

/// cargo xtask rootfs [--force]
pub fn run(args: &[String]) -> Result<(), String> {
    let root = workspace_root();
    let dir = root.join("testdata/rootfs");
    if dir.join("bin/busybox").is_file() && !args.iter().any(|a| a == "--force") {
        println!("rootfs already present at {}", dir.display());
        return Ok(());
    }
    let tarball = root.join("testdata/minirootfs.tar.gz");
    fs::create_dir_all(root.join("testdata")).map_err(|e| e.to_string())?;
    if !tarball.is_file() || args.iter().any(|a| a == "--force") {
        println!("downloading {URL}");
        let status = Command::new("curl")
            .args(["-sSL", "-o"])
            .arg(&tarball)
            .arg(URL)
            .status()
            .map_err(|e| format!("spawn curl: {e}"))?;
        if !status.success() {
            return Err("curl failed".into());
        }
    }
    if dir.exists() {
        fs::remove_dir_all(&dir).map_err(|e| e.to_string())?;
    }
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let status = Command::new("tar")
        .arg("-xzf")
        .arg(&tarball)
        .arg("-C")
        .arg(&dir)
        .status()
        .map_err(|e| format!("spawn tar: {e}"))?;
    if !status.success() {
        return Err("tar failed".into());
    }
    if !Path::new(&dir.join("bin/busybox")).is_file() {
        return Err("rootfs does not contain bin/busybox".into());
    }
    println!("rootfs ready at {}", dir.display());
    Ok(())
}
