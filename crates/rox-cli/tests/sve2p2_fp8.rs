//! getauxval/procfs guest for the 2023-DPISA HWCAP projection.
//!
//! The guest reads AT_HWCAP/AT_HWCAP2 and the /proc/cpuinfo Features line, printing the
//! exact bits this wave touched: HWCAP_SVE2P2 (AT_HWCAP 41), HWCAP2_SVE_B16B16 (45),
//! HWCAP2_FPMR (48) and HWCAP2_F8CVT/F8FMA/F8DP4/F8DP2/F8E4M3/F8E5M2 (51..=56).  sve2 and
//! max must report the full 2023-DPISA mask; baseline must keep every one of them clear.
//! T0/T1/T2 share the loader projection, so the guest is run under all three dispatchers.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

const CROSS_CC: &str = "aarch64-linux-gnu-gcc";
const SYSROOT: &str = "/usr/aarch64-linux-gnu";

const GUEST: &str = r#"
#include <stdio.h>
#include <string.h>
#include <sys/auxv.h>

static int cpuinfo_has(const char *want) {
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return 0;
    char line[4096];
    int found = 0;
    while (!found && fgets(line, sizeof line, f)) {
        char *colon = strchr(line, ':');
        if (!colon || strncmp(line, "Features", 8) != 0) continue;
        if (line[8] != ' ' && line[8] != '\t') continue;
        *colon = 0;
        for (char *tok = strtok(colon + 1, " \t\r\n"); tok; tok = strtok(0, " \t\r\n"))
            if (strcmp(tok, want) == 0) { found = 1; break; }
    }
    fclose(f);
    return found;
}

int main(void) {
    unsigned long h = getauxval(AT_HWCAP);
    unsigned long h2 = getauxval(AT_HWCAP2);
    unsigned long h2mask = (1UL << 45) | (1UL << 48) |
                           (1UL << 51) | (1UL << 52) | (1UL << 53) |
                           (1UL << 54) | (1UL << 55) | (1UL << 56);
    printf("sve2p2=%d b16b16=%d fpmr=%d f8cvt=%d f8fma=%d f8dp4=%d f8dp2=%d f8e4m3=%d f8e5m2=%d h41=%#llx h2new=%#llx ci=%d%d%d%d%d%d%d%d%d\n",
        !!(h & (1UL << 41)), !!(h2 & (1UL << 45)), !!(h2 & (1UL << 48)),
        !!(h2 & (1UL << 51)), !!(h2 & (1UL << 52)), !!(h2 & (1UL << 53)),
        !!(h2 & (1UL << 54)), !!(h2 & (1UL << 55)), !!(h2 & (1UL << 56)),
        (unsigned long long)(h & (1UL << 41)),
        (unsigned long long)(h2 & h2mask),
        cpuinfo_has("sve2p2"), cpuinfo_has("sve_b16b16"), cpuinfo_has("fpmr"),
        cpuinfo_has("f8cvt"), cpuinfo_has("f8fma"), cpuinfo_has("f8dp4"),
        cpuinfo_has("f8dp2"), cpuinfo_has("f8e4m3"), cpuinfo_has("f8e5m2"));
    return 0;
}
"#;

static GUEST_BIN: OnceLock<Option<PathBuf>> = OnceLock::new();

fn have(command: &str) -> bool {
    Command::new("sh")
        .args(["-c", &format!("command -v {command} >/dev/null 2>&1")])
        .status()
        .map(|status| status.success())
        .unwrap_or(false)
}

fn build() -> Option<PathBuf> {
    if !Path::new(SYSROOT).is_dir() || !have(CROSS_CC) {
        eprintln!("skipping getauxval guest: {CROSS_CC} or {SYSROOT} is missing");
        return None;
    }
    let dir = std::env::temp_dir().join(format!("rox-cli-sve2p2-fp8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    let source = dir.join("guest.c");
    std::fs::write(&source, GUEST).ok()?;
    let exe = dir.join("guest");
    let output = Command::new(CROSS_CC)
        .arg(&source)
        .arg("-o")
        .arg(&exe)
        .args(["-static", "-O2", "-march=armv8-a"])
        .output()
        .ok()?;
    assert!(
        output.status.success(),
        "cross compiler failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Some(exe)
}

fn guest() -> Option<&'static Path> {
    GUEST_BIN.get_or_init(build).as_deref()
}

fn rox() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rox"));
    for (key, _) in std::env::vars_os() {
        if key.to_string_lossy().starts_with("ROX_") {
            command.env_remove(key);
        }
    }
    command
}

fn run(tier: &str, persona: &str) -> Output {
    let guest = guest().expect("guest exists when the toolchain is present");
    let mut command = rox();
    command
        .arg("run")
        .arg(format!("--persona={persona}"))
        .arg(guest);
    match tier {
        "T1" => {
            command.env("ROX_JIT", "1").env("ROX_T2", "0");
        }
        "T2" => {
            command.env("ROX_T2", "1");
        }
        _ => {
            command.env("ROX_JIT", "0").env("ROX_T2", "0");
        }
    }
    command.output().expect("run rox")
}

fn expected(persona: &str) -> &'static str {
    // h2new masks HWCAP2 bits 45, 48 and 51..=56: 0x01f92_0000_0000_0000 for sve2/max and
    // 0 for baseline.  HWCAP_SVE2P2 is AT_HWCAP bit 41 (0x2_0000_0000), printed as h41.
    match persona {
        "baseline" => {
            "sve2p2=0 b16b16=0 fpmr=0 f8cvt=0 f8fma=0 f8dp4=0 f8dp2=0 f8e4m3=0 f8e5m2=0 h41=0 h2new=0 ci=000000000"
        }
        "sve2" | "max" => {
            "sve2p2=1 b16b16=1 fpmr=1 f8cvt=1 f8fma=1 f8dp4=1 f8dp2=1 f8e4m3=1 f8e5m2=1 h41=0x20000000000 h2new=0x1f9200000000000 ci=111111111"
        }
        other => panic!("unexpected persona {other}"),
    }
}

#[test]
fn getauxval_and_procfs_report_the_exact_new_bits() {
    if guest().is_none() {
        return;
    }
    for persona in ["baseline", "sve2", "max"] {
        for tier in ["T0", "T1", "T2"] {
            let output = run(tier, persona);
            assert!(
                output.status.success(),
                "{tier}/{persona} failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(
                String::from_utf8_lossy(&output.stdout).trim(),
                expected(persona),
                "{tier}/{persona}: auxv/procfs mismatch (stderr: {})",
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }
}
