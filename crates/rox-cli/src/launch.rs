//! Program launch helpers for the rox CLI: rootfs setup, PATH search, top-level `#!` scripts,
//! `rox shell` and `rox binfmt`.

use std::path::{Path, PathBuf};

use rox_linux_user::rootfs::{self, Bind, Rootfs};

/// The `PATH` a guest gets when its environment has none (the Debian/Ubuntu login default).
pub const DEFAULT_PATH: &str = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin";

/// Name of the binfmt_misc entry rox registers.
pub const BINFMT_NAME: &str = "rox-aarch64";
/// Where binfmt_misc lives.
pub const BINFMT_DIR: &str = "/proc/sys/fs/binfmt_misc";

/// ELF identification of an AArch64 executable or shared object, and the mask that ignores
/// the OS ABI byte and the low bit of e_type (so ET_EXEC and ET_DYN both match). These are the
/// same bytes qemu-binfmt-conf.sh registers for qemu-aarch64.
const AARCH64_MAGIC: [u8; 20] = [
    0x7f, b'E', b'L', b'F', 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x02, 0x00, 0xb7, 0x00,
];
const AARCH64_MASK: [u8; 20] = [
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
    0xfe, 0xff, 0xff, 0xff,
];

/// The flags rox registers with: `F` opens the interpreter at registration time (so it works
/// inside containers and chroots that do not contain rox), `P` preserves the program's
/// argv[0] (rox recognises a binfmt start, see [`binfmt_invocation`]).
pub const BINFMT_FLAGS: &str = "FP";

fn hex_escape(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("\\x{byte:02x}")).collect()
}

/// The string written to `/proc/sys/fs/binfmt_misc/register`.
pub fn binfmt_registration(interpreter: &Path) -> String {
    format!(
        ":{BINFMT_NAME}:M::{}:{}:{}:{BINFMT_FLAGS}",
        hex_escape(&AARCH64_MAGIC),
        hex_escape(&AARCH64_MASK),
        interpreter.display()
    )
}

/// What a binfmt action does: either the write it performs, or the command a non-root user
/// should run instead.
#[derive(Debug, PartialEq, Eq)]
pub struct BinfmtWrite {
    pub file: String,
    pub content: String,
}

impl BinfmtWrite {
    /// The shell command that performs this write with sudo.
    pub fn command(&self) -> String {
        format!(
            "echo '{}' | sudo tee {} >/dev/null",
            self.content, self.file
        )
    }
}

/// The write that registers rox.
pub fn binfmt_install(interpreter: &Path) -> BinfmtWrite {
    BinfmtWrite {
        file: format!("{BINFMT_DIR}/register"),
        content: binfmt_registration(interpreter),
    }
}

/// The write that removes rox's entry.
pub fn binfmt_uninstall() -> BinfmtWrite {
    BinfmtWrite {
        file: format!("{BINFMT_DIR}/{BINFMT_NAME}"),
        content: "-1".to_string(),
    }
}

/// Whether this process runs as root (effective uid 0).
pub fn is_root() -> bool {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: geteuid has no preconditions.
    unsafe { geteuid() == 0 }
}

/// Detect a start through binfmt_misc with the `P` flag and return `(program, argv)`.
///
/// The kernel then passes `[rox, filename, original argv0, args...]`, and `AT_EXECFN` (the
/// file the caller actually executed) is that same filename. A normal `rox ./prog` start has
/// rox's own path in `AT_EXECFN`, so the two cannot be confused.
pub fn binfmt_invocation(args: &[std::ffi::OsString]) -> Option<(String, Vec<String>)> {
    use std::os::unix::ffi::OsStrExt;
    unsafe extern "C" {
        fn getauxval(kind: u64) -> u64;
    }
    const AT_EXECFN: u64 = 31;
    if args.len() < 3 {
        return None;
    }
    // SAFETY: getauxval has no preconditions; AT_EXECFN points at a NUL-terminated string on
    // the initial stack that lives for the whole process.
    let execfn = unsafe { getauxval(AT_EXECFN) };
    if execfn == 0 {
        return None;
    }
    // SAFETY: see above.
    let execfn = unsafe { std::ffi::CStr::from_ptr(execfn as *const std::ffi::c_char) };
    if execfn.to_bytes() != args[1].as_bytes() {
        return None;
    }
    let program = args[1].to_string_lossy().into_owned();
    let argv = args[2..]
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    Some((program, argv))
}

/// Build the binds of a rootfs run: the defaults (unless disabled) plus every `--bind`.
pub fn rootfs_binds(specs: &[String], defaults: bool) -> Result<Vec<Bind>, String> {
    let mut binds = if defaults {
        rootfs::default_binds()
    } else {
        Vec::new()
    };
    for spec in specs {
        let bind = Bind::parse(spec)?;
        if !Path::new(std::ffi::OsStr::new(&*String::from_utf8_lossy(&bind.host))).exists() {
            return Err(format!(
                "--bind {spec}: {}: no such file or directory",
                String::from_utf8_lossy(&bind.host)
            ));
        }
        // A later bind for the same guest path replaces an earlier one (or a default).
        binds.retain(|existing| existing.guest != bind.guest);
        binds.push(bind);
    }
    Ok(binds)
}

/// One program to start: the host file the engine loads and the guest's view of it.
#[derive(Debug, PartialEq, Eq)]
pub struct Launch {
    /// Host path of the AArch64 ELF.
    pub host_path: String,
    /// Guest path of the ELF (what /proc/self/exe reports in rootfs mode).
    pub guest_path: String,
    /// The guest argv (after any `#!` rewriting).
    pub argv: Vec<String>,
    /// The script the user named, when the program is its `#!` interpreter.
    pub script: Option<String>,
}

/// Why a program could not be resolved.
#[derive(Debug, PartialEq, Eq)]
pub enum LaunchError {
    /// A bare name was not found in PATH.
    NotInPath(String),
    /// A script's interpreter is missing.
    MissingInterpreter { script: String, interp: String },
    /// Too many nested `#!` interpreters.
    Loop(String),
    /// The program path itself could not be resolved (rootfs ELOOP).
    Resolve(String, i32),
}

/// Parse the `#!` line of a script: the interpreter and its one optional argument.
pub fn parse_shebang(bytes: &[u8]) -> Option<(String, Option<String>)> {
    let line = bytes.strip_prefix(b"#!")?;
    let line = &line[..line.len().min(256)];
    let end = line
        .iter()
        .position(|&byte| byte == b'\n')
        .unwrap_or(line.len());
    let text = String::from_utf8_lossy(&line[..end]);
    let text = text.trim_matches(|c| c == ' ' || c == '\t' || c == '\r');
    if text.is_empty() {
        return None;
    }
    match text.split_once([' ', '\t']) {
        Some((interp, rest)) => {
            let rest = rest.trim_matches(|c| c == ' ' || c == '\t');
            Some((
                interp.to_string(),
                (!rest.is_empty()).then(|| rest.to_string()),
            ))
        }
        None => Some((text.to_string(), None)),
    }
}

/// Map a guest program path to its host file.
///
/// In rootfs mode the path is resolved inside the root (absolute, or relative to `cwd`, the
/// guest working directory). With a sysroot, an absolute path is tried in the sysroot first and
/// then on the host (qemu `-L` semantics). Otherwise the path is a host path.
fn host_file(
    guest: &str,
    rootfs: Option<&Rootfs>,
    sysroot: Option<&Path>,
    cwd: &str,
) -> Result<(String, String), LaunchError> {
    if let Some(rootfs) = rootfs {
        let absolute = if guest.starts_with('/') {
            guest.to_string()
        } else {
            format!("{}/{guest}", cwd.trim_end_matches('/'))
        };
        let canonical = rootfs
            .resolve(absolute.as_bytes(), true)
            .map_err(|errno| LaunchError::Resolve(guest.to_string(), errno))?;
        let host = rootfs.to_host(&canonical);
        return Ok((
            String::from_utf8_lossy(&host).into_owned(),
            String::from_utf8_lossy(&canonical).into_owned(),
        ));
    }
    if let (Some(root), Some(relative)) = (sysroot, guest.strip_prefix('/')) {
        let candidate = root.join(relative);
        if candidate.exists() {
            return Ok((candidate.to_string_lossy().into_owned(), guest.to_string()));
        }
    }
    Ok((guest.to_string(), guest.to_string()))
}

/// Resolve the program a user named: PATH search for a bare name, rootfs/sysroot mapping, and
/// `#!` scripts (the interpreter becomes the program, as the kernel's script handler does).
pub fn resolve_program(
    argv: &[String],
    path_var: &str,
    rootfs: Option<&Rootfs>,
    sysroot: Option<&Path>,
    cwd: &str,
) -> Result<Launch, LaunchError> {
    let name = &argv[0];
    let program = if name.contains('/') {
        name.clone()
    } else if rootfs.is_none() && Path::new(name).exists() {
        // Compatibility: `rox prog` has always meant ./prog.
        name.clone()
    } else {
        let found = match rootfs {
            Some(_) => rootfs::search_path(name, path_var, rootfs),
            None => search_host_path(name, path_var, sysroot),
        };
        found.ok_or_else(|| LaunchError::NotInPath(name.clone()))?
    };
    let mut argv = argv.to_vec();
    let (mut host, mut guest) = host_file(&program, rootfs, sysroot, cwd)?;
    let mut named = program;
    let mut script: Option<String> = None;
    for _ in 0..4 {
        let mut header = [0u8; 258];
        let n = read_prefix(&host, &mut header);
        let Some((interp, argument)) = parse_shebang(&header[..n]) else {
            return Ok(Launch {
                host_path: host,
                guest_path: guest,
                argv,
                script,
            });
        };
        let mut next = vec![interp.clone()];
        next.extend(argument);
        // The script argument is the path the caller named (inside the guest namespace).
        next.push(if rootfs.is_some() {
            guest.clone()
        } else {
            named.clone()
        });
        next.extend_from_slice(&argv[1..]);
        argv = next;
        let (interp_host, interp_guest) = host_file(&interp, rootfs, sysroot, cwd)?;
        if !Path::new(&interp_host).exists() {
            return Err(LaunchError::MissingInterpreter {
                script: guest,
                interp,
            });
        }
        script.get_or_insert_with(|| named.clone());
        host = interp_host;
        guest = interp_guest;
        named = interp;
    }
    Err(LaunchError::Loop(name.clone()))
}

/// Read up to `buf.len()` bytes from the start of a file (0 when it cannot be read).
fn read_prefix(path: &str, buf: &mut [u8]) -> usize {
    use std::io::Read;
    let Ok(mut file) = std::fs::File::open(path) else {
        return 0;
    };
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) | Err(_) => break,
            Ok(n) => total += n,
        }
    }
    total
}

/// Search the host `PATH`, preferring an AArch64 program in the sysroot's copy of each
/// directory (qemu `-L` semantics: sysroot first, then the host).
fn search_host_path(name: &str, path_var: &str, sysroot: Option<&Path>) -> Option<String> {
    use std::os::unix::fs::PermissionsExt;
    let executable = |path: &Path| {
        std::fs::metadata(path)
            .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
    };
    for dir in path_var.split(':') {
        let dir = if dir.is_empty() { "." } else { dir };
        let candidate = PathBuf::from(dir).join(name);
        if let (Some(root), Ok(relative)) = (sysroot, candidate.strip_prefix("/"))
            && executable(&root.join(relative))
        {
            return Some(candidate.to_string_lossy().into_owned());
        }
        if executable(&candidate) {
            return Some(candidate.to_string_lossy().into_owned());
        }
    }
    None
}

/// The shell `rox shell` starts: the rootfs's bash, else its sh.
pub fn pick_shell(rootfs: &Rootfs) -> Option<&'static str> {
    ["/bin/bash", "/bin/sh"].into_iter().find(|shell| {
        rootfs
            .resolve(shell.as_bytes(), true)
            .map(|canonical| {
                Path::new(std::ffi::OsStr::new(&*String::from_utf8_lossy(
                    &rootfs.to_host(&canonical),
                )))
                .is_file()
            })
            .unwrap_or(false)
    })
}

/// The environment of `rox shell`: a clean login environment, like `env -i` plus the few host
/// variables a terminal session needs.
pub fn shell_environment(shell: &str, home: &str, fake_root: bool) -> Vec<String> {
    let term = std::env::var("TERM").unwrap_or_else(|_| "xterm-256color".to_string());
    let user = if fake_root {
        "root".to_string()
    } else {
        std::env::var("USER").unwrap_or_else(|_| "user".to_string())
    };
    let mut env = vec![
        format!("PATH={DEFAULT_PATH}"),
        format!("HOME={home}"),
        format!("TERM={term}"),
        "LANG=C.UTF-8".to_string(),
        format!("SHELL={shell}"),
        format!("USER={user}"),
        format!("LOGNAME={user}"),
    ];
    for name in [
        "COLORTERM",
        "LINES",
        "COLUMNS",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    ] {
        if let Ok(value) = std::env::var(name) {
            env.push(format!("{name}={value}"));
        }
    }
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binfmt_registration_matches_the_aarch64_elf_magic() {
        let text = binfmt_registration(Path::new("/usr/local/bin/rox"));
        assert_eq!(
            text,
            ":rox-aarch64:M::\\x7f\\x45\\x4c\\x46\\x02\\x01\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x02\\x00\\xb7\\x00:\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\x00\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\xff\\xfe\\xff\\xff\\xff:/usr/local/bin/rox:FP"
        );
        // binfmt_misc limits: magic and mask are the same length and the line fits a page.
        let fields: Vec<&str> = text.split(':').collect();
        assert_eq!(fields.len(), 8);
        assert_eq!(fields[4].len(), fields[5].len());
        let install = binfmt_install(Path::new("/usr/local/bin/rox"));
        assert_eq!(install.file, "/proc/sys/fs/binfmt_misc/register");
        assert!(install.command().starts_with("echo ':rox-aarch64:M::"));
        assert!(
            install
                .command()
                .ends_with("| sudo tee /proc/sys/fs/binfmt_misc/register >/dev/null")
        );
        assert_eq!(
            binfmt_uninstall().command(),
            "echo '-1' | sudo tee /proc/sys/fs/binfmt_misc/rox-aarch64 >/dev/null"
        );
    }

    #[test]
    fn the_magic_matches_executables_and_shared_objects() {
        for e_type in [2u8, 3u8] {
            let mut header = AARCH64_MAGIC;
            header[16] = e_type;
            header[7] = 3; // any OS ABI
            let matches = header
                .iter()
                .zip(AARCH64_MAGIC.iter().zip(AARCH64_MASK.iter()))
                .all(|(byte, (magic, mask))| byte & mask == magic & mask);
            assert!(matches, "e_type {e_type}");
        }
    }

    #[test]
    fn shebang_lines_parse_like_the_kernel() {
        assert_eq!(
            parse_shebang(b"#!/bin/sh\necho"),
            Some(("/bin/sh".into(), None))
        );
        assert_eq!(
            parse_shebang(b"#! /usr/bin/env  python3 -u \n"),
            Some(("/usr/bin/env".into(), Some("python3 -u".into())))
        );
        assert_eq!(parse_shebang(b"#!\n"), None);
        assert_eq!(parse_shebang(b"\x7fELF"), None);
    }
}
