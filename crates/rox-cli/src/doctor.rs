//! `rox doctor`: check the host for everything rox uses and print what is missing.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Magic of the AArch64 little-endian ELF executable binfmt_misc entry.
const AARCH64_MAGIC: &str = "7f454c460201010000000000000000000200b700";

#[derive(Default)]
struct Report {
    failed: bool,
}

impl Report {
    fn ok(&self, what: &str, detail: impl AsRef<str>) {
        println!("  OK  {what}: {}", detail.as_ref());
    }
    /// A problem; `required` problems make the exit status nonzero.
    fn warn(&mut self, required: bool, what: &str, detail: impl AsRef<str>) {
        println!("  !   {what}: {}", detail.as_ref());
        self.failed |= required;
    }
    fn hint(&self, text: &str) {
        println!("      hint: {text}");
    }
}

pub fn run() -> u8 {
    let mut r = Report::default();
    println!("rox doctor ({})", env!("CARGO_PKG_VERSION"));
    println!("cpu:");
    cpu(&mut r);
    println!("sysroot:");
    sysroot(&mut r);
    println!("binfmt:");
    binfmt(&mut r);
    println!("code cache:");
    cache(&mut r);
    println!("qemu:");
    qemu(&mut r);
    println!("system mode:");
    system(&mut r);
    println!("profile:");
    profile(&mut r);
    if r.failed {
        println!("result: problems found");
        1
    } else {
        println!("result: ok");
        0
    }
}

macro_rules! feature {
    ($r:expr, $name:tt, $required:expr, $why:expr) => {{
        let present = std::arch::is_x86_feature_detected!($name);
        let what = format!("cpu {}", $name);
        if present {
            $r.ok(&what, "present");
        } else if $required {
            $r.warn(true, &what, format!("missing (required: {})", $why));
        } else {
            $r.warn(false, &what, format!("missing (optional: {})", $why));
        }
    }};
}

#[cfg(target_arch = "x86_64")]
fn cpu(r: &mut Report) {
    // The T1/T2 backends emit VEX-encoded AVX2 and FMA code (x86-64-v3 baseline).
    feature!(r, "avx2", true, "vector code generation");
    feature!(r, "fma", true, "fused multiply-add");
    feature!(r, "bmi1", false, "faster bit tests");
    feature!(r, "bmi2", false, "faster shifts");
    feature!(r, "lzcnt", false, "faster CLZ");
    feature!(r, "popcnt", false, "faster CNT");
    feature!(r, "aes", false, "AES instructions");
    feature!(r, "pclmulqdq", false, "PMULL / CRC");
    feature!(r, "sse4.2", false, "CRC32");
    feature!(r, "avx512f", false, "benefit only");
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu(r: &mut Report) {
    r.warn(true, "cpu arch", "rox needs an x86-64 host");
}

fn sysroot(r: &mut Report) {
    let explicit = std::env::var_os("ROX_SYSROOT").map(PathBuf::from);
    match rox_linux_user::Sysroot::discover(explicit.as_deref()) {
        Some(sr) => {
            r.ok("sysroot", sr.root().display().to_string());
            match sr.resolve_interp(b"/lib/ld-linux-aarch64.so.1") {
                Some(p) => r.ok("dynamic loader", p.display().to_string()),
                None => {
                    r.warn(
                        false,
                        "dynamic loader",
                        "ld-linux-aarch64.so.1 not found in sysroot",
                    );
                    r.hint("only dynamically linked programs need it");
                }
            }
        }
        None => {
            r.warn(false, "sysroot", "none found (static programs still run)");
            r.hint(
                "pass --sysroot DIR or set ROX_SYSROOT; on Debian/Ubuntu, \
                 `apt install libc6-arm64-cross` provides /usr/aarch64-linux-gnu",
            );
        }
    }
}

fn binfmt(r: &mut Report) {
    let dir = Path::new("/proc/sys/fs/binfmt_misc");
    let Ok(entries) = std::fs::read_dir(dir) else {
        r.warn(false, "binfmt_misc", "not mounted");
        r.hint("mount -t binfmt_misc none /proc/sys/fs/binfmt_misc");
        return;
    };
    r.ok("binfmt_misc", "mounted");
    let mut found = false;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name == "register" || name == "status" {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let interp = text
            .lines()
            .find_map(|l| l.strip_prefix("interpreter "))
            .unwrap_or("?")
            .trim()
            .to_string();
        let is_arm = text.contains(AARCH64_MAGIC) || name.contains("aarch64");
        if !is_arm && !interp.contains("rox") {
            continue;
        }
        found = true;
        let state = text.lines().next().unwrap_or("").trim().to_string();
        let what = format!("binfmt {name}");
        let detail = format!("{state}, interpreter {interp}");
        if state == "enabled" {
            r.ok(&what, detail);
        } else {
            r.warn(false, &what, detail);
        }
    }
    if !found {
        r.warn(false, "binfmt aarch64", "no AArch64 entry registered");
        r.hint("optional: lets the kernel run arm64 binaries directly through rox");
    }
}

fn cache(r: &mut Report) {
    match std::env::var_os("ROX_AOT_CACHE") {
        Some(p) => {
            let p = PathBuf::from(p);
            if p.is_file() {
                r.ok("ROX_AOT_CACHE", format!("{} (readable file)", p.display()));
            } else {
                r.warn(
                    false,
                    "ROX_AOT_CACHE",
                    format!("{} does not exist", p.display()),
                );
            }
        }
        None => r.ok("ROX_AOT_CACHE", "not set (no cache is loaded)"),
    }
    // `rox aot` writes <PROGRAM>.roxaot (or ROX_AOT_DUMP); there is no implicit cache directory.
    let target = std::env::var_os("ROX_AOT_DUMP")
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok());
    match target {
        Some(p) => {
            let dir = if p.is_dir() {
                p.clone()
            } else {
                p.parent().map(Path::to_path_buf).unwrap_or(p.clone())
            };
            let dir = if dir.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                dir
            };
            if writable(&dir) {
                r.ok("aot output dir", format!("{} (writable)", dir.display()));
            } else {
                r.warn(
                    false,
                    "aot output dir",
                    format!("{} is not writable", dir.display()),
                );
            }
        }
        None => r.warn(false, "aot output dir", "cannot determine"),
    }
    // The transparent cache (`rox cache`): on by default, kept between runs.
    match rox_cli::xcache::location() {
        Some(dir) if !rox_cli::xcache::enabled() => {
            r.ok("code cache", format!("off ({} unused)", dir.display()));
        }
        Some(dir) => {
            let files = rox_cli::xcache::files(&dir);
            let total: u64 = files.iter().map(|(_, size)| size).sum();
            let probe = if dir.is_dir() {
                Some(dir.clone())
            } else {
                dir.ancestors().find(|d| d.is_dir()).map(Path::to_path_buf)
            };
            let detail = format!(
                "{} ({} files, {:.1} MiB)",
                dir.display(),
                files.len(),
                total as f64 / f64::from(1u32 << 20)
            );
            if probe.is_some_and(|d| writable(&d)) {
                r.ok("code cache", detail);
            } else {
                r.warn(false, "code cache", format!("{detail} is not writable: runs start cold"));
            }
        }
        None => r.warn(false, "code cache", "no directory (HOME unset): runs start cold"),
    }
}

/// The settings profile a run would use and what overrides it (`rox config` has the detail).
fn profile(r: &mut Report) {
    use rox_cli::knobs::{self, Class, ConfigFile, Flags, Source};
    let env = |name: &str| std::env::var(name).ok();
    let file = match ConfigFile::load(&env) {
        Ok(file) => file,
        Err(error) => {
            r.warn(true, "config file", error);
            return;
        }
    };
    match knobs::resolve(&Flags::default(), &env, file.as_ref()) {
        Ok(resolved) => {
            let overrides: Vec<String> = resolved
                .settings
                .iter()
                .filter(|s| s.knob.class != Class::Debug)
                .filter(|s| matches!(s.source, Source::File | Source::Env | Source::Flag))
                .map(|s| format!("{}={} ({})", s.knob.name, s.shown(), s.source.name()))
                .collect();
            let mut detail = format!(
                "{} (from {})",
                resolved.profile.name(),
                resolved.profile_source.name()
            );
            if let Some(path) = &resolved.config {
                detail.push_str(&format!(", config {}", path.display()));
            }
            r.ok("active profile", detail);
            if !overrides.is_empty() {
                r.ok("overrides", overrides.join(", "));
            }
        }
        Err(error) => r.warn(true, "profile", error),
    }
}

fn writable(dir: &Path) -> bool {
    let probe = dir.join(format!(".rox-doctor-{}", std::process::id()));
    let ok = std::fs::File::create(&probe).is_ok();
    let _ = std::fs::remove_file(&probe);
    ok
}

fn qemu(r: &mut Report) {
    let out = Command::new("qemu-aarch64").arg("--version").output();
    match out {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            r.ok("qemu-aarch64", text.lines().next().unwrap_or("present"));
        }
        _ => {
            r.warn(
                false,
                "qemu-aarch64",
                "not found in PATH (only needed for comparisons)",
            );
        }
    }
}

/// `rox system`: the cached Alpine images and the curl it downloads them with.
fn system(r: &mut Report) {
    match crate::system::fetch::alpine_cached() {
        Some(files) => r.ok(
            "alpine images",
            format!(
                "cached ({})",
                files.kernel.parent().unwrap_or(Path::new("")).display()
            ),
        ),
        None => {
            let curl = Command::new("curl")
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success());
            let place = crate::system::fetch::cache_dir().map_or_else(
                || "~/.cache/rox/system".to_string(),
                |d| d.display().to_string(),
            );
            if curl {
                r.ok(
                    "alpine images",
                    format!("not downloaded yet; `rox system --alpine` fetches 18 MB into {place}"),
                );
            } else {
                r.warn(
                    false,
                    "alpine images",
                    "not downloaded and curl is missing (needed by `rox system --alpine`)",
                );
            }
        }
    }
    match Command::new("qemu-system-aarch64")
        .arg("--version")
        .output()
    {
        Ok(o) if o.status.success() => {
            let text = String::from_utf8_lossy(&o.stdout);
            r.ok(
                "qemu-system-aarch64",
                text.lines().next().unwrap_or("present"),
            );
        }
        _ => r.ok(
            "qemu-system-aarch64",
            "not found (only needed for comparisons)",
        ),
    }
}
