//! rox command-line entry point.
//!
//! ```text
//! rox [OPTIONS] <PROGRAM> [ARGS]...          run an AArch64 Linux program (implicit `run`)
//! rox run [OPTIONS] <PROGRAM> [ARGS]...      the same, spelled out
//! rox aot [OPTIONS] <PROGRAM> [ARGS]...      train the persistent code cache
//! rox shell [OPTIONS] [DIR] [ARGS]...       login shell of an AArch64 root filesystem
//! rox binfmt install|uninstall|status        register rox with binfmt_misc
//! rox info <ELF>                             show ELF load information
//! rox disasm <HEXWORD>...                    decode instruction words
//! rox system [OPTIONS]                       boot an arm64 Linux kernel (full-system mode)
//! ```
//!
//! Options are only recognised before PROGRAM; everything after it belongs to the guest, so
//! `rox ./tool --help` prints the tool's help, not rox's.
//!
//! Engine selection (first match wins): `--engine`, `ROX_ENGINE`, the legacy `ROX_T2` /
//! `ROX_JIT` switches (if either is set, the old rules apply exactly: ROX_T2 enabled selects T2,
//! else ROX_JIT enabled selects T1, else the interpreter), and finally the default, the tiered
//! T2 engine. `--strace` (and `ROX_TRACE`) work with every engine. `ROX_T2_LEGACY=1` turns an
//! explicitly requested T2 into the previous T2 lifter/backend.
//!
//! The engine choice is per host process and needs no propagation: a guest `fork` is a host
//! fork of this process and a guest `execve` of another AArch64 image is performed in place by
//! the same dispatcher, so children keep the engine (and persona, sysroot) of their parent.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use clap::builder::styling::Style;
use clap::error::ErrorKind;
use clap::{Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use rox_a64::{Persona, disasm};
use rox_cli::PersonaChoice;

mod launch;

mod doctor;
mod stats;
mod system;

use stats::StatsFormat;

/// rox itself failed: bad usage, bad configuration or an internal error (as env(1) uses 125).
const EXIT_ROX: u8 = 125;
/// The program exists but cannot be run: not an AArch64 ELF, permission denied, ...
const EXIT_CANNOT_RUN: u8 = 126;
/// The program (or the dynamic loader it names) was not found.
const EXIT_NOT_FOUND: u8 = 127;

/// A failure of rox itself, printed as one `rox:` line plus an optional hint.
#[derive(Debug, PartialEq, Eq)]
struct CliError {
    code: u8,
    message: String,
    hint: Option<String>,
}

impl CliError {
    fn new(code: u8, message: impl Into<String>) -> Self {
        CliError {
            code,
            message: message.into(),
            hint: None,
        }
    }

    fn usage(message: impl Into<String>) -> Self {
        Self::new(EXIT_ROX, message)
    }

    fn hint(mut self, hint: impl Into<String>) -> Self {
        self.hint = Some(hint.into());
        self
    }
}

impl From<String> for CliError {
    fn from(message: String) -> Self {
        CliError::usage(message)
    }
}

/// The execution engine of `rox run`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum Engine {
    /// Tiered JIT: T1 everywhere, hot loops re-optimised as regions (default)
    #[value(alias = "tiered")]
    T2,
    /// Baseline JIT: every block translated once, no tier-up
    #[value(alias = "jit")]
    T1,
    /// Reference interpreter: slow; for differential testing
    #[value(alias = "t0", alias = "interpreter")]
    Interp,
    /// The previous T2 lifter/backend (also: ROX_T2_LEGACY=1 with an explicit t2)
    #[value(name = "t2-legacy", hide = true)]
    T2Legacy,
}

impl Engine {
    fn name(self) -> &'static str {
        match self {
            Engine::T2 => "t2",
            Engine::T1 => "t1",
            Engine::Interp => "interp",
            Engine::T2Legacy => "t2-legacy",
        }
    }
}

/// How guest threads run (`--threads`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum ThreadMode {
    /// One host thread runs every guest thread cooperatively (the opt-out; also used with
    /// -g, an AOT cache, ROX_FAST_CLOCK and --engine interp)
    Coop,
    /// Every guest thread runs on its own host thread (default; t1 and t2)
    Parallel,
}

/// Where the engine choice came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EngineSource {
    Flag,
    RoxEngine,
    Legacy,
    Default,
}

#[derive(Parser, Debug)]
#[command(
    name = "rox",
    about = "Run AArch64 (arm64) Linux programs on x86-64",
    override_usage = "rox [OPTIONS] <PROGRAM> [ARGS]...\n       rox <COMMAND> [OPTIONS] [ARGS]...",
    disable_help_subcommand = true,
    subcommand_value_name = "COMMAND",
    subcommand_help_heading = "Commands"
)]
struct Cli {
    #[command(flatten)]
    options: RunOptions,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Run an AArch64 Linux program (the default: `rox PROGRAM` means `rox run PROGRAM`)
    Run(RunCommand),
    /// Run a program once and save its translated code to <PROGRAM>.roxaot
    Aot(RunCommand),
    /// Start the login shell of an AArch64 root filesystem (rootfs mode)
    Shell(ShellCommand),
    /// Register rox as the binfmt_misc handler for AArch64 programs
    Binfmt {
        #[command(subcommand)]
        action: BinfmtAction,
    },
    /// Show the ELF header and load segments of a program
    Info {
        /// The ELF file to inspect
        #[arg(value_name = "ELF")]
        path: String,
    },
    /// Decode AArch64 instruction words given in hex
    Disasm {
        /// CPU persona that decides which extensions decode
        #[arg(long, visible_alias = "cpu", value_name = "NAME")]
        persona: Option<PersonaChoice>,
        /// 32-bit instruction words, e.g. d503201f (a 0x prefix is accepted)
        #[arg(value_name = "HEXWORD", required = true)]
        words: Vec<String>,
    },
    /// Boot an arm64 Linux kernel on an emulated virt machine (full-system mode)
    System(system::SystemCommand),
    /// Check the host: CPU features, sysroot, binfmt, code cache, qemu
    Doctor,
    /// Show the effective profile and knob settings (`--list`: every knob)
    Config {
        /// List every knob with its class, default, performance value and description
        #[arg(long)]
        list: bool,
    },
    /// Show or clear the on-disk code cache (translated code kept between runs)
    Cache {
        #[command(subcommand)]
        action: Option<CacheAction>,
    },
    /// Implicit `run`: any other first word is the program.
    #[command(external_subcommand)]
    Program(Vec<String>),
}

#[derive(Args, Debug)]
struct ShellCommand {
    #[command(flatten)]
    options: RunOptions,
    /// The root filesystem (an extracted arm64 distribution, e.g. ubuntu-base)
    #[arg(value_name = "DIR")]
    dir: Option<PathBuf>,
    /// Arguments for the shell (e.g. -c 'command')
    #[arg(
        value_name = "ARGS",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    args: Vec<String>,
}

#[derive(Subcommand, Debug, Clone, Copy, PartialEq, Eq)]
enum CacheAction {
    /// Show where the cache is, whether it is on, and how much it holds (the default)
    Status,
    /// Delete every cached file
    Clear,
}

#[derive(Subcommand, Debug, Clone, Copy, PartialEq, Eq)]
enum BinfmtAction {
    /// Register rox (needs root; otherwise prints the command to run)
    Install,
    /// Remove rox's registration (needs root; otherwise prints the command to run)
    Uninstall,
    /// Show whether rox (or another emulator) handles AArch64 programs
    Status,
}

#[derive(Args, Debug)]
struct RunCommand {
    #[command(flatten)]
    options: RunOptions,
    /// The AArch64 program, followed by its arguments (passed through unchanged)
    #[arg(
        value_name = "PROGRAM",
        required = true,
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    argv: Vec<String>,
}

#[derive(Args, Debug, Default, Clone)]
struct RunOptions {
    /// Engine: t2 (default), t1, interp [env: ROX_ENGINE]
    #[arg(
        long,
        value_enum,
        value_name = "ENGINE",
        hide_possible_values = true,
        ignore_case = true
    )]
    engine: Option<Engine>,
    /// Root filesystem for dynamically linked programs [env: ROX_SYSROOT]
    #[arg(short = 'L', long, value_name = "DIR")]
    sysroot: Option<PathBuf>,
    /// Run inside an AArch64 root filesystem: every guest path resolves in DIR (proot-like)
    #[arg(long, short = 'R', value_name = "DIR")]
    rootfs: Option<PathBuf>,
    /// With --rootfs: make host path HOST visible at GUEST (default: the same path; repeatable)
    #[arg(long = "bind", short = 'b', value_name = "HOST[:GUEST]")]
    binds: Vec<String>,
    /// With --rootfs: do not bind /dev, /tmp, /etc/resolv.conf and /etc/hosts by default. A
    /// root or --fake-root guest cannot change the bound host /dev: chmod/chown/utimes there
    /// are accepted but dropped, unlink/rename/create are refused (EPERM)
    #[arg(long)]
    no_default_binds: bool,
    /// Report uid/gid 0 to the program and ignore chown failures (like proot -0)
    #[arg(long, visible_alias = "root")]
    fake_root: bool,
    /// CPU persona: baseline (default), sve, sve2, sme, sme2, neoverse-n2, armv9.4, max
    #[arg(long, visible_alias = "cpu", value_name = "NAME")]
    persona: Option<PersonaChoice>,
    /// Guest threads: parallel (default; one host thread each) or coop (one host thread
    /// schedules them all). Coop is still used with -g, an AOT cache, ROX_FAST_CLOCK and
    /// --engine interp [env: ROX_THREADS]
    #[arg(long, value_enum, value_name = "MODE", ignore_case = true)]
    threads: Option<ThreadMode>,
    /// Keep translated code on disk and reuse it in later runs of the same program,
    /// including its child processes (the default; see `rox cache`) [env: ROX_CODE_CACHE=1]
    #[arg(long, overrides_with = "no_code_cache")]
    code_cache: bool,
    /// Do not use the on-disk code cache, whatever ROX_CODE_CACHE says [env: ROX_CODE_CACHE=0]
    #[arg(long, overrides_with = "code_cache")]
    no_code_cache: bool,
    /// Set VAR in the guest environment (repeatable)
    #[arg(short = 'E', long = "set-env", value_name = "VAR=VALUE")]
    set_env: Vec<String>,
    /// Remove VAR from the guest environment (repeatable)
    #[arg(short = 'U', long = "unset-env", value_name = "VAR")]
    unset_env: Vec<String>,
    /// Pass NAME to the program as argv[0] instead of PROGRAM
    #[arg(short = '0', long, value_name = "NAME")]
    argv0: Option<String>,
    /// Print a summary when the program exits (text, or --stats=json)
    #[arg(
        long,
        value_enum,
        value_name = "FORMAT",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "text"
    )]
    stats: Option<StatsFormat>,
    /// Log system calls to stderr, qemu-style: name(args) = result
    #[arg(long, visible_alias = "trace-syscalls")]
    strace: bool,
    /// The guest's base environment instead of the host's (set by `rox shell`).
    #[arg(skip)]
    env_override: Option<Vec<String>>,
    /// Write the --strace log to PATH instead of stderr (implies --strace)
    #[arg(long, value_name = "PATH")]
    strace_file: Option<PathBuf>,
    /// Wait for gdb on PORT (or HOST:PORT) before the first instruction
    #[arg(short = 'g', long = "gdb", value_name = "[HOST:]PORT")]
    gdb: Option<String>,
    /// Settings profile: compatibility (default; exact) or performance (assumes AAPCS64
    /// code, see `rox config --list`) [env: ROX_PROFILE]
    #[arg(long, value_name = "PROFILE", value_parser = rox_cli::knobs::Profile::parse)]
    profile: Option<rox_cli::knobs::Profile>,
    /// Set a knob for this run, e.g. --set t1_abi_call_flags=1 (repeatable; overrides the
    /// profile, the config file and ROX_* variables; see `rox config --list`)
    #[arg(long = "set", value_name = "NAME=VALUE")]
    knobs: Vec<String>,
}

impl RunOptions {
    /// Options given after the subcommand override the ones given before it.
    fn merge(self, later: RunOptions) -> RunOptions {
        let mut set_env = self.set_env;
        set_env.extend(later.set_env);
        let mut unset_env = self.unset_env;
        unset_env.extend(later.unset_env);
        RunOptions {
            engine: later.engine.or(self.engine),
            sysroot: later.sysroot.or(self.sysroot),
            rootfs: later.rootfs.or(self.rootfs),
            binds: {
                let mut binds = self.binds;
                binds.extend(later.binds);
                binds
            },
            no_default_binds: self.no_default_binds || later.no_default_binds,
            fake_root: self.fake_root || later.fake_root,
            persona: later.persona.or(self.persona),
            threads: later.threads.or(self.threads),
            code_cache: later.code_cache || (self.code_cache && !later.no_code_cache),
            no_code_cache: later.no_code_cache || (self.no_code_cache && !later.code_cache),
            set_env,
            unset_env,
            argv0: later.argv0.or(self.argv0),
            stats: later.stats.or(self.stats),
            strace: self.strace || later.strace,
            env_override: later.env_override.or(self.env_override),
            strace_file: later.strace_file.or(self.strace_file),
            gdb: later.gdb.or(self.gdb),
            profile: later.profile.or(self.profile),
            knobs: {
                let mut knobs = self.knobs;
                knobs.extend(later.knobs);
                knobs
            },
        }
    }
}

fn after_help() -> String {
    let h = Style::new().bold().underline();
    let b = Style::new().bold();
    format!(
        "Arguments after PROGRAM are passed to it unchanged: `rox ./tool --help` shows the tool's help.
Use `rox run PROGRAM` when the program is named like a command (run, aot, info, disasm, system).

{h}Engines:{h:#}
  {b}t2{b:#}       tiered JIT: T1 plus re-optimisation of hot loops (default)
  {b}t1{b:#}       baseline JIT, no tier-up
  {b}interp{b:#}   reference interpreter (slow; used for differential testing)

{h}Environment:{h:#}
  {b}ROX_ENGINE{b:#}        engine when --engine is not given (t2, t1, interp)
  {b}ROX_SYSROOT{b:#}       same as --sysroot [default: the first of /usr/aarch64-linux-gnu,
                    /usr/gnemul/qemu-aarch64, /etc/qemu-binfmt/aarch64 that exists]
  {b}ROX_PROFILE{b:#}       same as --profile (compatibility [default], performance)
  {b}ROX_CONFIG{b:#}        config file [default: $XDG_CONFIG_HOME/rox/config.toml]; lines
                    `profile = \"performance\"` and `<knob> = <value>` (`rox config`)
  {b}ROX_PERSONA{b:#}       same as --persona (legacy name: ROX_CPU)
  {b}ROX_THREADS{b:#}       same as --threads (parallel [default], coop)
  {b}ROX_STLR{b:#}          how STLR stays ordered before a later LDAR with parallel threads:
                    lazy [default] (plain store; the fence runs at the next LDAR),
                    xchg (a full barrier at every STLR)
  {b}ROX_STRICT_EXCLUSIVE{b:#} 1: LDXR/STXR behave like a hardware reservation (STXR fails
                    after any atomic store to the same 16 bytes, even one that put the old
                    value back); exclusives and LSE atomics then run in the interpreter,
                    which is slow. Default: STXR is a compare-and-swap (as in qemu-user)
  {b}ROX_AOT_CACHE{b:#}     load a code cache saved by `rox aot`
  {b}ROX_AOT_DUMP{b:#}      where `rox aot` saves the cache [default: <PROGRAM>.roxaot]
  {b}ROX_CODE_CACHE{b:#}    0: same as --no-code-cache (on by default: translated code
                    kept in ROX_CODE_CACHE_DIR, default $XDG_CACHE_HOME/rox/codecache,
                    capped at ROX_CODE_CACHE_MAX [2g]; `rox cache clear` empties it)
  {b}ROX_STEP_BUDGET{b:#}   fail after N guest instructions (bounds runaway programs)
  {b}ROX_CODE_CACHE_SIZE{b:#} JIT code cache size, e.g. 64k or 256m; flushed when full
                    [default: 512m, reserved and committed lazily]
  {b}ROX_PROC_TRACE{b:#}    log guest fork/exec/exit events
  {b}ROX_TRACE{b:#}         same as --strace
  {b}ROX_JIT, ROX_T2{b:#}   legacy switches; if either is set: ROX_T2=1 selects t2, else
                    ROX_JIT=1 selects t1, else interp
  Engine precedence: --engine, ROX_ENGINE, ROX_T2/ROX_JIT, default t2.
  ROX_* variables are never passed to the program.

{h}Exit status:{h:#}
  The program's exit status, or 128+N if it was killed by signal N.
  125 if rox failed, 126 if the program cannot be run, 127 if it was not found.

{h}Examples:{h:#}
  rox ./hello                          run a static aarch64 program
  rox -L /srv/arm64-root ./app -v      dynamically linked program with its root filesystem
  rox --rootfs ubuntu-arm64 /bin/bash  a whole arm64 distribution (binds /dev, /tmp, resolv.conf)
  rox shell ubuntu-arm64               its login shell; add --fake-root to look like root
  rox -E LANG=C -U DISPLAY ./tool      change the program's environment
  rox --engine t1 --stats ./bench      baseline JIT, print statistics at exit
  rox --strace ./app                   trace system calls
  rox -g 1234 ./app                    debug with: gdb-multiarch -ex 'target remote :1234' ./app
  rox aot ./app && ROX_AOT_CACHE=./app.roxaot rox ./app"
    )
}

fn long_version() -> String {
    let build = option_env!("ROX_BUILD_ID")
        .filter(|id| !id.is_empty())
        .map(|id| format!(" ({id})"))
        .unwrap_or_default();
    format!(
        "{}{build}\ntarget:     {}\nprofile:    {}\nT1 codegen: v{}\nengines:    t2 (default), t1, interp",
        env!("CARGO_PKG_VERSION"),
        env!("ROX_BUILD_TARGET"),
        env!("ROX_BUILD_PROFILE"),
        rox_t1::CODEGEN_VERSION,
    )
}

fn short_version() -> String {
    match option_env!("ROX_BUILD_ID").filter(|id| !id.is_empty()) {
        Some(id) => format!("{} ({id})", env!("CARGO_PKG_VERSION")),
        None => env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn command() -> clap::Command {
    let after = after_help();
    Cli::command()
        .version(short_version())
        .long_version(long_version())
        .after_help(after)
        .mut_subcommand("run", |run| {
            run.override_usage("rox run [OPTIONS] <PROGRAM> [ARGS]...").after_help("Everything after PROGRAM is passed to it unchanged. See `rox --help` for engines and environment variables.")
        })
        .mut_subcommand("aot", |aot| {
            aot.override_usage("rox aot [OPTIONS] <PROGRAM> [ARGS]...").long_about(
                "Run a program once and save the code it translated, so later runs start warm.\n\
                 The cache is written to <PROGRAM>.roxaot (or ROX_AOT_DUMP) and loaded by\n\
                 ROX_AOT_CACHE=<file> rox PROGRAM.",
            )
        })
        .mut_subcommand("system", |sys| {
            sys.override_usage(
                "rox system --kernel <FILE> [--initrd <FILE>] [--disk <FILE>] [OPTIONS]\n       \
                 rox system --alpine [OPTIONS]",
            )
            .after_help(system::AFTER_HELP)
        })
}

fn main() -> ExitCode {
    rox_linux_user::shuffle::init_from_env();
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if let Some((program, argv)) = launch::binfmt_invocation(&args) {
        let options = RunOptions {
            argv0: argv.first().cloned(),
            ..RunOptions::default()
        };
        let mut guest_argv = vec![program];
        guest_argv.extend(argv.into_iter().skip(1));
        let code = match run_program(options, guest_argv, Mode::Run) {
            Ok(code) => code,
            Err(error) => report(&error),
        };
        return ExitCode::from(code);
    }
    let code = match parse(args) {
        Ok(cli) => match dispatch(cli) {
            Ok(code) => code,
            Err(error) => report(&error),
        },
        Err(code) => code,
    };
    ExitCode::from(code)
}

/// Parse the command line; clap's own output (help, version, usage errors) is printed here.
fn parse<I, T>(args: I) -> Result<Cli, u8>
where
    I: IntoIterator<Item = T>,
    T: Into<std::ffi::OsString> + Clone,
{
    let matches = command().try_get_matches_from(args).map_err(|error| {
        let _ = error.print();
        match error.kind() {
            ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => 0,
            _ => EXIT_ROX,
        }
    })?;
    Cli::from_arg_matches(&matches).map_err(|error| {
        let _ = error.print();
        EXIT_ROX
    })
}

fn report(error: &CliError) -> u8 {
    eprintln!("rox: {}", error.message);
    if let Some(hint) = &error.hint {
        eprintln!("hint: {hint}");
    }
    error.code
}

fn dispatch(cli: Cli) -> Result<u8, CliError> {
    match cli.command {
        None => {
            eprint!("{}", command().render_help());
            Ok(EXIT_ROX)
        }
        Some(Command::Doctor) => Ok(doctor::run()),
        Some(Command::Config { list }) => config_command(&cli.options, list),
        Some(Command::Cache { action }) => Ok(cache_command(action.unwrap_or(CacheAction::Status))),
        Some(Command::Program(argv)) => run_program(cli.options, argv, Mode::Run),
        Some(Command::Run(run)) => run_program(cli.options.merge(run.options), run.argv, Mode::Run),
        Some(Command::Aot(run)) => run_program(cli.options.merge(run.options), run.argv, Mode::Aot),
        Some(Command::Shell(shell)) => {
            run_shell(cli.options.merge(shell.options), shell.dir, shell.args)
        }
        Some(Command::Binfmt { action }) => binfmt(action),
        Some(Command::Info { path }) => {
            info(&path)?;
            Ok(0)
        }
        Some(Command::Disasm { persona, words }) => {
            let persona = PersonaChoice::resolve(persona.or(cli.options.persona))?.persona();
            disasm_words(&words, persona)?;
            Ok(0)
        }
        Some(Command::System(system)) => system::run(system),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Run,
    Aot,
}

/// Sets one of rox's own control variables for the rest of this process.
fn set_control_var(name: &str, value: impl AsRef<std::ffi::OsStr>) {
    // SAFETY: called from main() while parsing the command line, before rox starts any thread,
    // so no other thread can be reading the environment concurrently.
    unsafe { std::env::set_var(name, value) };
}

/// The `--profile`/`--set` half of the options.
fn knob_flags(options: &RunOptions) -> rox_cli::knobs::Flags {
    rox_cli::knobs::Flags {
        profile: options.profile,
        sets: options.knobs.clone(),
    }
}

/// `rox config`: the effective settings and where each came from, or `--list`.
fn config_command(options: &RunOptions, list: bool) -> Result<u8, CliError> {
    if list {
        print!("{}", rox_cli::knobs::render_list());
        return Ok(0);
    }
    let env = |name: &str| std::env::var(name).ok();
    let file = rox_cli::knobs::ConfigFile::load(&env)?;
    let resolved = rox_cli::knobs::resolve(&knob_flags(options), &env, file.as_ref())?;
    print!("{}", rox_cli::knobs::render(&resolved));
    Ok(0)
}

fn run_program(options: RunOptions, argv: Vec<String>, mode: Mode) -> Result<u8, CliError> {
    // The profile, the config file and --set become ROX_* variables first: every lookup below
    // (and in the engines) reads them from the environment, and children inherit them.
    // SAFETY: called from main() before rox starts any thread.
    unsafe { rox_cli::knobs::init(&knob_flags(&options)) }.map_err(CliError::usage)?;
    let persona = PersonaChoice::resolve(options.persona)?;
    // ROX_STRICT_EXCLUSIVE: configure the interpreter before any guest code runs.
    rox_cli::strict_exclusive();
    match options.threads {
        // The dispatchers (and every guest process forked from this one) read the variable.
        Some(ThreadMode::Parallel) => set_control_var("ROX_THREADS", "parallel"),
        Some(ThreadMode::Coop) => set_control_var("ROX_THREADS", "coop"),
        None => {
            if let Some(value) = std::env::var_os("ROX_THREADS")
                && value != "parallel"
                && value != "coop"
                && !value.is_empty()
            {
                return Err(CliError::usage(format!(
                    "ROX_THREADS={}: unknown mode (expected coop or parallel)",
                    value.to_string_lossy()
                )));
            }
        }
    }
    if let Some(dir) = &options.sysroot {
        if !dir.is_dir() {
            return Err(CliError::usage(format!(
                "--sysroot {}: not a directory",
                dir.display()
            )));
        }
        // The loader, the execve path and the syscall layer all read ROX_SYSROOT.
        set_control_var("ROX_SYSROOT", dir);
    }
    let rootfs = setup_rootfs(&options)?;
    if options.fake_root {
        set_control_var("ROX_FAKE_ROOT", "1");
    }
    if options.code_cache {
        rox_cli::xcache::set_enabled(true);
    } else if options.no_code_cache {
        rox_cli::xcache::set_enabled(false);
    }
    let var = |name: &str| std::env::var(name).ok();
    let (engine, source) = select_engine(options.engine, var)?;
    if argv.is_empty() {
        return Err(CliError::usage("no program given"));
    }
    let base_env = options
        .env_override
        .clone()
        .unwrap_or_else(rox_cli::guest_env);
    let env = guest_environment(base_env, &options.set_env, &options.unset_env)?;
    let launch = resolve_launch(&argv, &env, rootfs.as_ref())?;
    let path = launch.host_path.clone();
    if rootfs.is_some() {
        set_control_var("ROX_ROOTFS_EXE", &launch.guest_path);
    }
    check_program(&path).map_err(|error| {
        // Messages name the guest path the user typed, not the host file behind it.
        let message = match &rootfs {
            Some(_) => error.message.replace(&path, &launch.guest_path),
            None => error.message,
        };
        let message = match &launch.script {
            Some(script) => format!("{script}: #! interpreter {message}"),
            None => message,
        };
        CliError { message, ..error }
    })?;
    drop(rootfs);
    let mut guest_argv = launch.argv;
    if let Some(name) = options.argv0 {
        guest_argv[0] = name;
    }
    if mode == Mode::Aot {
        return run_aot_guest(&path, &guest_argv, &env, persona);
    }
    if source == EngineSource::Legacy && env_enabled("ROX_T2") && env_enabled("ROX_JIT") {
        eprintln!("rox: ROX_T2=1 takes precedence over ROX_JIT=1");
    }
    let trace =
        options.strace || options.strace_file.is_some() || std::env::var_os("ROX_TRACE").is_some();
    if trace {
        rox_linux_user::strace::init(options.strace_file.as_deref()).map_err(|error| {
            CliError::usage(format!(
                "--strace-file {}: {error}",
                options
                    .strace_file
                    .as_deref()
                    .unwrap_or(std::path::Path::new(""))
                    .display()
            ))
        })?;
    }
    if options.stats.is_some() {
        rox_cli::request_stats();
    }
    if let Some(address) = &options.gdb {
        if !matches!(engine, Engine::T2 | Engine::T1) {
            return Err(CliError::usage(format!(
                "--gdb is supported by the t2 and t1 engines, not --engine {}",
                engine.name()
            )));
        }
        rox_cli::debug::listen(address, &path, persona.persona())
            .map_err(|error| CliError::usage(format!("--gdb {address}: {error}")))?;
    }
    // `rox` exits right after the guest: dropping the address space would only repeat work.
    rox_cli::skip_teardown();
    let started = std::time::Instant::now();
    let (code, jit, legacy) =
        run_guest(engine, &path, &guest_argv, &env, persona, trace).map_err(CliError::from)?;
    if let Some(format) = options.stats
        && !jit.is_some_and(|stats| stats.child_process)
    {
        let summary = stats::Summary {
            engine: engine.name(),
            profile: rox_cli::knobs::summary(),
            wall: started.elapsed(),
            exit_code: code,
            jit,
            legacy,
        };
        eprint!("{}", summary.render(format));
    }
    Ok(code)
}

/// Validate `--rootfs` and export it (with its binds) to the engines; returns the rootfs the
/// CLI itself uses to resolve the program.
fn setup_rootfs(options: &RunOptions) -> Result<Option<rox_linux_user::rootfs::Rootfs>, CliError> {
    let Some(dir) = &options.rootfs else {
        if !options.binds.is_empty() || options.no_default_binds {
            return Err(CliError::usage(
                "--bind and --no-default-binds need --rootfs DIR",
            ));
        }
        return Ok(None);
    };
    if !dir.is_dir() {
        return Err(CliError::usage(format!(
            "--rootfs {}: not a directory",
            dir.display()
        )));
    }
    let binds = launch::rootfs_binds(&options.binds, !options.no_default_binds)?;
    let rootfs = rox_linux_user::rootfs::Rootfs::new(dir, binds.clone())
        .map_err(|error| CliError::usage(format!("--rootfs {}: {error}", dir.display())))?;
    // The engines and every guest process read these: the syscall layer resolves paths in the
    // rootfs and the loader finds the program interpreter in it.
    set_control_var("ROX_ROOTFS", rootfs.root());
    set_control_var(
        "ROX_ROOTFS_BINDS",
        rox_linux_user::rootfs::encode_binds(&binds),
    );
    set_control_var("ROX_SYSROOT", rootfs.root());
    Ok(Some(rootfs))
}

/// Resolve PROGRAM: PATH search for a bare name, the rootfs or sysroot mapping, and a `#!`
/// script's interpreter.
fn resolve_launch(
    argv: &[String],
    env: &[String],
    rootfs: Option<&rox_linux_user::rootfs::Rootfs>,
) -> Result<launch::Launch, CliError> {
    let name = &argv[0];
    let guest_path_var = env
        .iter()
        .find_map(|entry| entry.strip_prefix("PATH="))
        .map(str::to_string);
    let path_var = match rootfs {
        Some(_) => guest_path_var.unwrap_or_else(|| launch::DEFAULT_PATH.to_string()),
        None => std::env::var("PATH").unwrap_or_else(|_| launch::DEFAULT_PATH.to_string()),
    };
    let sysroot = std::env::var_os("ROX_SYSROOT").map(PathBuf::from);
    let cwd = std::env::var("ROX_ROOTFS_CWD").ok().unwrap_or_else(|| {
        let host = std::env::current_dir().unwrap_or_default();
        rootfs
            .and_then(|rootfs| {
                use std::os::unix::ffi::OsStrExt;
                rootfs.to_guest(host.as_os_str().as_bytes())
            })
            .map(|guest| String::from_utf8_lossy(&guest).into_owned())
            .unwrap_or_else(|| "/".to_string())
    });
    launch::resolve_program(argv, &path_var, rootfs, sysroot.as_deref(), &cwd).map_err(|error| {
        match error {
            launch::LaunchError::NotInPath(name) => {
                let error = CliError::new(
                    EXIT_NOT_FOUND,
                    format!("{name}: command not found in PATH"),
                );
                if rootfs.is_some() {
                    error.hint("PATH was searched inside the rootfs; pass a guest path such as /usr/bin/NAME")
                } else {
                    error.hint(format!(
                        "use ./{name} for a file in this directory \
                         (commands: run, aot, shell, binfmt, info, disasm, system; see rox --help)"
                    ))
                }
            }
            launch::LaunchError::MissingInterpreter { script, interp } => CliError::new(
                EXIT_NOT_FOUND,
                format!("{script}: interpreter {interp} not found"),
            )
            .hint(if rootfs.is_some() {
                "the interpreter is looked up inside the rootfs".to_string()
            } else {
                "an absolute interpreter is looked up in the sysroot first, then on the host"
                    .to_string()
            }),
            launch::LaunchError::Loop(name) => CliError::new(
                EXIT_CANNOT_RUN,
                format!("{name}: too many levels of #! interpreters"),
            ),
            launch::LaunchError::Resolve(name, _) => CliError::new(
                EXIT_CANNOT_RUN,
                format!("{name}: too many levels of symbolic links"),
            ),
        }
    })
    .inspect(|launch| {
        if launch.argv.first() != Some(name) && std::env::var_os("ROX_PROC_TRACE").is_some() {
            eprintln!("rox: {name} runs as {:?}", launch.argv);
        }
    })
}

/// `rox shell [DIR] [ARGS]...`: the rootfs's login shell with a clean environment.
fn run_shell(
    mut options: RunOptions,
    dir: Option<PathBuf>,
    args: Vec<String>,
) -> Result<u8, CliError> {
    if let Some(dir) = dir {
        options.rootfs = Some(dir);
    }
    let Some(root) = options.rootfs.clone() else {
        return Err(CliError::usage("rox shell: no root filesystem given").hint(
            "rox shell DIR, where DIR is an extracted arm64 distribution, e.g. ubuntu-base from \
             https://cdimage.ubuntu.com/ubuntu-base/releases/24.04/release/ \
             (mkdir ubuntu && tar -xzf ubuntu-base-24.04.*-base-arm64.tar.gz -C ubuntu)",
        ));
    };
    if !root.is_dir() {
        return Err(CliError::usage(format!(
            "rox shell: {}: not a directory",
            root.display()
        )));
    }
    let binds = launch::rootfs_binds(&options.binds, !options.no_default_binds)?;
    let rootfs = rox_linux_user::rootfs::Rootfs::new(&root, binds)
        .map_err(|error| CliError::usage(format!("rox shell: {}: {error}", root.display())))?;
    let shell = launch::pick_shell(&rootfs).ok_or_else(|| {
        CliError::new(
            EXIT_NOT_FOUND,
            format!("rox shell: {}: no /bin/bash or /bin/sh", root.display()),
        )
    })?;
    let home = "/root";
    let home_exists = rootfs
        .resolve(home.as_bytes(), true)
        .map(|canonical| {
            std::path::Path::new(std::ffi::OsStr::new(&*String::from_utf8_lossy(
                &rootfs.to_host(&canonical),
            )))
            .is_dir()
        })
        .unwrap_or(false);
    set_control_var("ROX_ROOTFS_CWD", if home_exists { home } else { "/" });
    options.env_override = Some(launch::shell_environment(shell, home, options.fake_root));
    // A leading '-' in argv[0] makes every shell a login shell (it reads /etc/profile).
    let login = format!("-{}", shell.rsplit('/').next().unwrap_or("sh"));
    let mut argv = vec![shell.to_string()];
    argv.extend(args);
    options.argv0 = Some(login);
    run_program(options, argv, Mode::Run)
}

/// `rox binfmt install|uninstall|status`.
fn binfmt(action: BinfmtAction) -> Result<u8, CliError> {
    let entry = PathBuf::from(launch::BINFMT_DIR).join(launch::BINFMT_NAME);
    let write = match action {
        BinfmtAction::Status => {
            if !PathBuf::from(launch::BINFMT_DIR).join("status").exists() {
                println!("binfmt_misc is not mounted at {}", launch::BINFMT_DIR);
                println!(
                    "mount it with: sudo mount -t binfmt_misc binfmt_misc {}",
                    launch::BINFMT_DIR
                );
                return Ok(1);
            }
            let mut registered = false;
            match std::fs::read_to_string(&entry) {
                Ok(text) => {
                    registered = true;
                    println!("{}: registered", launch::BINFMT_NAME);
                    for line in text.lines() {
                        println!("  {line}");
                    }
                }
                Err(_) => println!("{}: not registered", launch::BINFMT_NAME),
            }
            // Another emulator for the same magic (qemu-user-binfmt) competes with rox.
            if let Ok(dir) = std::fs::read_dir(launch::BINFMT_DIR) {
                for item in dir.flatten() {
                    let name = item.file_name().to_string_lossy().into_owned();
                    if name != launch::BINFMT_NAME
                        && let Ok(text) = std::fs::read_to_string(item.path())
                        && text.contains("magic 7f454c460201010000000000000000000200b700")
                    {
                        println!("note: {name} also handles AArch64 programs:");
                        for line in text.lines() {
                            println!("  {line}");
                        }
                    }
                }
            }
            return Ok(if registered { 0 } else { 1 });
        }
        BinfmtAction::Install => {
            let exe = std::env::current_exe()
                .and_then(std::fs::canonicalize)
                .map_err(|error| CliError::usage(format!("cannot locate rox itself: {error}")))?;
            launch::binfmt_install(&exe)
        }
        BinfmtAction::Uninstall => launch::binfmt_uninstall(),
    };
    if action == BinfmtAction::Uninstall && !entry.exists() {
        println!("{}: not registered", launch::BINFMT_NAME);
        return Ok(0);
    }
    if !launch::is_root() {
        println!("Registering binfmt handlers needs root. Run:");
        println!("  {}", write.command());
        return Ok(0);
    }
    std::fs::write(&write.file, &write.content)
        .map_err(|error| CliError::usage(format!("{}: {error}", write.file)))?;
    println!(
        "{}: {}",
        launch::BINFMT_NAME,
        if action == BinfmtAction::Install {
            "registered"
        } else {
            "removed"
        }
    );
    Ok(0)
}

/// Treats an environment variable as enabled unless it is unset or exactly "0".
fn env_enabled(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| value != "0")
}

/// Choose the engine; see the module documentation for the precedence.
fn select_engine(
    flag: Option<Engine>,
    var: impl Fn(&str) -> Option<String>,
) -> Result<(Engine, EngineSource), CliError> {
    let enabled = |name: &str| var(name).is_some_and(|value| value != "0");
    let (engine, source) = if let Some(engine) = flag {
        (engine, EngineSource::Flag)
    } else if let Some(value) = var("ROX_ENGINE").filter(|value| !value.is_empty()) {
        let engine = Engine::from_str(value.trim(), true).map_err(|_| {
            CliError::usage(format!(
                "ROX_ENGINE={value}: unknown engine (expected t2, t1 or interp)"
            ))
        })?;
        (engine, EngineSource::RoxEngine)
    } else if var("ROX_T2").is_some() || var("ROX_JIT").is_some() {
        let engine = if enabled("ROX_T2") {
            Engine::T2
        } else if enabled("ROX_JIT") {
            Engine::T1
        } else {
            Engine::Interp
        };
        (engine, EngineSource::Legacy)
    } else {
        (Engine::T2, EngineSource::Default)
    };
    let engine =
        if engine == Engine::T2 && source != EngineSource::Default && enabled("ROX_T2_LEGACY") {
            Engine::T2Legacy
        } else {
            engine
        };
    Ok((engine, source))
}

/// Apply -U and -E to the guest environment (unsets first, then sets).
fn guest_environment(
    mut env: Vec<String>,
    set: &[String],
    unset: &[String],
) -> Result<Vec<String>, CliError> {
    fn key(entry: &str) -> &str {
        entry.split_once('=').map_or(entry, |(key, _)| key)
    }
    for name in unset {
        if name.is_empty() || name.contains('=') {
            return Err(CliError::usage(format!(
                "-U {name}: expected a variable name"
            )));
        }
        env.retain(|entry| key(entry) != name);
    }
    for entry in set {
        match entry.split_once('=') {
            Some((name, _)) if !name.is_empty() => {
                env.retain(|existing| key(existing) != name);
                env.push(entry.clone());
            }
            _ => {
                return Err(CliError::usage(format!("-E {entry}: expected VAR=VALUE")));
            }
        }
    }
    Ok(env)
}

/// Human name of an ELF e_machine value.
fn machine_name(machine: u16, class: u8) -> String {
    match (machine, class) {
        (62, _) => "x86_64".into(),
        (3, _) => "i386 (32-bit x86)".into(),
        (40, _) => "32-bit ARM".into(),
        (183, 1) => "AArch64 ILP32".into(),
        (183, _) => "AArch64".into(),
        (243, _) => "RISC-V".into(),
        (8, _) => "MIPS".into(),
        (20, _) | (21, _) => "PowerPC".into(),
        (22, _) => "s390".into(),
        (258, _) => "LoongArch".into(),
        (other, _) => format!("e_machine {other}"),
    }
}

/// Map a failure to open or read the program to a friendly error.
fn open_error(path: &str, error: &std::io::Error) -> CliError {
    match error.kind() {
        std::io::ErrorKind::NotFound => {
            let error = CliError::new(EXIT_NOT_FOUND, format!("{path}: no such file or directory"));
            if path.contains('/') {
                error
            } else {
                error.hint(format!(
                    "use ./{path} for a file in this directory \
                     (commands: run, aot, shell, binfmt, info, disasm, system; see rox --help)"
                ))
            }
        }
        std::io::ErrorKind::PermissionDenied => {
            CliError::new(EXIT_CANNOT_RUN, format!("{path}: permission denied"))
        }
        std::io::ErrorKind::IsADirectory => {
            CliError::new(EXIT_CANNOT_RUN, format!("{path}: is a directory"))
        }
        _ => CliError::new(EXIT_CANNOT_RUN, format!("{path}: {error}")),
    }
}

/// Check that PROGRAM is an AArch64 executable rox can start, before handing it to an engine.
///
/// The engines would fail too, but with loader-level messages; this gives one line with the
/// reason and a hint, and the exit codes a shell uses (126 cannot execute, 127 not found).
fn check_program(path: &str) -> Result<(), CliError> {
    let mut file = std::fs::File::open(path).map_err(|error| open_error(path, &error))?;
    if file.metadata().is_ok_and(|meta| meta.is_dir()) {
        return Err(CliError::new(
            EXIT_CANNOT_RUN,
            format!("{path}: is a directory"),
        ));
    }
    let mut header = Vec::with_capacity(64);
    (&mut file)
        .take(64)
        .read_to_end(&mut header)
        .map_err(|error| open_error(path, &error))?;
    if !header.starts_with(b"\x7fELF") {
        if header.starts_with(b"#!") {
            let line = header[2..]
                .split(|&byte| byte == b'\n')
                .next()
                .map(|line| String::from_utf8_lossy(line).trim().to_string())
                .unwrap_or_default();
            return Err(CliError::new(
                EXIT_CANNOT_RUN,
                format!("{path}: is a script (#!{line}), not an ELF program"),
            )
            .hint(format!(
                "rox starts ELF programs only; run an AArch64 {} under rox with the script \
                 as its argument",
                line.split_whitespace().next().unwrap_or("interpreter")
            )));
        }
        return Err(
            CliError::new(EXIT_CANNOT_RUN, format!("{path}: not an ELF program"))
                .hint("rox runs AArch64 Linux ELF executables"),
        );
    }
    if header.len() < 64 {
        return Err(CliError::new(
            EXIT_CANNOT_RUN,
            format!("{path}: truncated ELF header"),
        ));
    }
    let class = header[4];
    let machine = u16::from_le_bytes([header[18], header[19]]);
    if header[5] != 1 {
        return Err(CliError::new(
            EXIT_CANNOT_RUN,
            format!("{path}: big-endian ELF programs are not supported"),
        ));
    }
    if machine != 183 || class != 2 {
        let name = machine_name(machine, class);
        let error = CliError::new(
            EXIT_CANNOT_RUN,
            format!("{path}: this is an {name} program, not AArch64"),
        );
        return Err(match machine {
            62 | 3 => error.hint(format!(
                "x86 programs run natively; run it directly: {path}"
            )),
            40 | 183 => error.hint("rox runs 64-bit AArch64 programs only"),
            _ => error.hint("rox runs AArch64 (arm64) Linux programs"),
        });
    }
    let ty = u16::from_le_bytes([header[16], header[17]]);
    if ty != 2 && ty != 3 {
        let what = match ty {
            1 => "a relocatable object (.o)",
            4 => "a core dump",
            _ => "not an executable",
        };
        return Err(CliError::new(EXIT_CANNOT_RUN, format!("{path}: is {what}")));
    }
    if let Some(interp) = read_interp(&mut file, &header) {
        check_interp(path, &interp)?;
    }
    Ok(())
}

/// The PT_INTERP path of a 64-bit little-endian ELF, if it has one and it can be read.
fn read_interp(file: &mut std::fs::File, header: &[u8]) -> Option<Vec<u8>> {
    use std::io::{Seek, SeekFrom};
    let phoff = u64::from_le_bytes(header[32..40].try_into().ok()?);
    let phentsize = u16::from_le_bytes([header[54], header[55]]) as u64;
    let phnum = u16::from_le_bytes([header[56], header[57]]) as u64;
    if phentsize != 56 || phnum == 0 || phnum > 256 {
        return None;
    }
    file.seek(SeekFrom::Start(phoff)).ok()?;
    let mut table = vec![0u8; (phnum * phentsize) as usize];
    file.read_exact(&mut table).ok()?;
    let ph = table
        .chunks_exact(56)
        .find(|ph| u32::from_le_bytes([ph[0], ph[1], ph[2], ph[3]]) == 3)?;
    let offset = u64::from_le_bytes(ph[8..16].try_into().ok()?);
    let size = u64::from_le_bytes(ph[32..40].try_into().ok()?);
    if size == 0 || size > 4096 {
        return None;
    }
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut interp = vec![0u8; size as usize];
    file.read_exact(&mut interp).ok()?;
    let end = interp
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(interp.len());
    interp.truncate(end);
    Some(interp)
}

/// Check that a dynamically linked program's loader resolves the way the engines resolve it.
fn check_interp(path: &str, interp: &[u8]) -> Result<(), CliError> {
    let shown = String::from_utf8_lossy(interp);
    let explicit = std::env::var_os("ROX_SYSROOT").map(PathBuf::from);
    let hint = "pass --sysroot DIR (or set ROX_SYSROOT) to an AArch64 root filesystem; \
                on Debian/Ubuntu, `apt install libc6-arm64-cross` provides /usr/aarch64-linux-gnu";
    let Some(sysroot) = rox_linux_user::Sysroot::discover(explicit.as_deref()) else {
        return Err(CliError::new(
            EXIT_NOT_FOUND,
            format!("{path}: dynamically linked (needs {shown}), but no AArch64 sysroot was found"),
        )
        .hint(hint));
    };
    if sysroot.resolve_interp(interp).is_none() {
        return Err(CliError::new(
            EXIT_NOT_FOUND,
            format!(
                "{path}: dynamic loader {shown} not found in sysroot {}",
                sysroot.root().display()
            ),
        )
        .hint(hint));
    }
    Ok(())
}

/// Run the guest; returns its exit status and the JIT counters or legacy T2 report.
fn run_guest(
    engine: Engine,
    elf: &str,
    argv: &[String],
    env: &[String],
    persona: PersonaChoice,
    trace: bool,
) -> Result<(u8, Option<rox_cli::JitStats>, Option<String>), String> {
    let mut jit = None;
    let mut legacy = None;
    let code = match engine {
        Engine::T2 => {
            // T1 plus region tier-up of hot loops.
            let (code, stats) = rox_cli::run_t2_tiered_persona(elf, argv, env, persona)?;
            let stats = rox_cli::with_fp_trap_counts(stats);
            if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
                eprintln!("rox jit: {stats:?}");
            }
            jit = Some(stats);
            code
        }
        Engine::T2Legacy => {
            let (code, stats) = rox_cli::run_t2_with_persona(elf, argv, env, persona.persona())?;
            if std::env::var_os("ROX_T2_VERBOSE").is_some() {
                eprintln!("rox t2: {}", stats.report());
            }
            legacy = Some(stats.report());
            code
        }
        Engine::T1 => {
            let (code, stats) = rox_cli::run_jit_persona(elf, argv, env, persona)?;
            let stats = rox_cli::with_fp_trap_counts(stats);
            if std::env::var_os("ROX_JIT_VERBOSE").is_some() {
                eprintln!("rox jit: {stats:?}");
            }
            jit = Some(stats);
            code
        }
        Engine::Interp => {
            let mut options = rox_linux_user::RunOptions::with_persona(persona.persona());
            options.trace = trace;
            // The same budget as the T1/T2 dispatchers: unlimited unless ROX_STEP_BUDGET sets one.
            options.step_budget = rox_cli::step_budget();
            // The T1/T2 dispatchers read the same variable; honouring it here keeps differential
            // tests of the acquisition rules on the T0 reference path.
            if std::env::var_os("ROX_NO_CTTY").is_some() {
                options.controlling_terminal = false;
            }
            rox_linux_user::run_static_with(elf, argv, env, options)
                .map_err(|err| err.to_string())?
                .code
        }
    };
    Ok(((code & 0xff) as u8, jit, legacy))
}

/// Trains the persistent T1 cache for one ELF and writes it next to the binary.
///
/// The output defaults to `<elf>.roxaot` and can be overridden with `ROX_AOT_DUMP`. Guest
/// arguments are passed through, so the trainer sees the same code paths a later cached run
/// will. This is the `rox aot` driver; `rox run` uses the resulting file via `ROX_AOT_CACHE`.
fn run_aot_guest(
    elf: &str,
    argv: &[String],
    env: &[String],
    persona: PersonaChoice,
) -> Result<u8, CliError> {
    let out = std::env::var_os("ROX_AOT_DUMP")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(format!("{elf}.roxaot")));
    let (code, stats) = rox_cli::run_aot_with_persona(elf, argv, env, out, persona.persona())?;
    eprintln!("rox aot: {stats:?}");
    Ok((code & 0xff) as u8)
}

fn disasm_words(words: &[String], persona: Persona) -> Result<(), String> {
    if words.is_empty() {
        return Err("usage: rox disasm <hexword>...".into());
    }
    for (i, raw) in words.iter().enumerate() {
        let text = raw.trim_start_matches("0x").trim_start_matches("0X");
        let word = u32::from_str_radix(text, 16).map_err(|e| format!("{raw}: {e}"))?;
        let addr = 0x1000 + (i as u64) * 4;
        let inst = rox_a64::decode(word, addr, &persona);
        let mut rendered = String::new();
        disasm::write_inst(&inst, &mut rendered).map_err(|e| format!("format: {e}"))?;
        println!("{addr:08x}: {word:08x}  {rendered}");
    }
    Ok(())
}

fn info(path: &str) -> Result<(), CliError> {
    let bytes = std::fs::read(path).map_err(|error| open_error(path, &error))?;
    let elf = Elf::parse(&bytes).map_err(|error| CliError::usage(format!("{path}: {error}")))?;
    println!("file:    {path}");
    println!("class:   64-bit");
    println!("machine: {}", machine_name(elf.machine, 2));
    println!("type:    {}", elf.ty_name());
    println!("entry:   {:#x}", elf.entry);
    println!("phnum:   {}", elf.phdrs.len());
    for (i, ph) in elf.phdrs.iter().enumerate() {
        println!(
            "  [{i}] vaddr={:#x} filesz={:#x} memsz={:#x} flags={}{}{} align={:#x}",
            ph.vaddr,
            ph.filesz,
            ph.memsz,
            if ph.flags & 4 != 0 { "R" } else { "-" },
            if ph.flags & 2 != 0 { "W" } else { "-" },
            if ph.flags & 1 != 0 { "X" } else { "-" },
            ph.align
        );
    }
    Ok(())
}

struct Phdr {
    vaddr: u64,
    filesz: u64,
    memsz: u64,
    flags: u32,
    align: u64,
}

struct Elf {
    ty: u16,
    machine: u16,
    entry: u64,
    phdrs: Vec<Phdr>,
}

impl Elf {
    fn ty_name(&self) -> &'static str {
        match self.ty {
            2 => "ET_EXEC",
            3 => "ET_DYN (static-PIE or shared object)",
            _ => "other",
        }
    }

    fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 64 {
            return Err("truncated ELF header".into());
        }
        if &bytes[0..4] != b"\x7fELF" {
            return Err("not an ELF file".into());
        }
        if bytes[4] != 2 {
            return Err("not a 64-bit ELF".into());
        }
        if bytes[5] != 1 {
            return Err("not a little-endian ELF".into());
        }
        let ty = u16::from_le_bytes([bytes[16], bytes[17]]);
        let machine = u16::from_le_bytes([bytes[18], bytes[19]]);
        let entry = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
        let phoff = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let phentsize = u16::from_le_bytes([bytes[54], bytes[55]]);
        let phnum = u16::from_le_bytes([bytes[56], bytes[57]]);
        let mut phdrs = Vec::new();
        if phentsize as usize == 56 {
            for i in 0..phnum as u64 {
                let off = phoff
                    .checked_add(i * 56)
                    .ok_or("program header offset overflow")? as usize;
                if off + 56 > bytes.len() {
                    return Err("truncated program header table".into());
                }
                let p = &bytes[off..off + 56];
                phdrs.push(Phdr {
                    flags: u32::from_le_bytes(p[4..8].try_into().unwrap()),
                    vaddr: u64::from_le_bytes(p[16..24].try_into().unwrap()),
                    filesz: u64::from_le_bytes(p[32..40].try_into().unwrap()),
                    memsz: u64::from_le_bytes(p[40..48].try_into().unwrap()),
                    align: u64::from_le_bytes(p[48..56].try_into().unwrap()),
                });
            }
        }
        Ok(Elf {
            ty,
            machine,
            entry,
            phdrs,
        })
    }
}

/// `rox cache [status|clear]`.
fn cache_command(action: CacheAction) -> u8 {
    let Some(dir) = rox_cli::xcache::location() else {
        eprintln!("rox: no code cache directory (set ROX_CODE_CACHE_DIR, XDG_CACHE_HOME or HOME)");
        return 1;
    };
    let files = rox_cli::xcache::files(&dir);
    let total: u64 = files.iter().map(|(_, size)| size).sum();
    let mib = |bytes: u64| bytes as f64 / f64::from(1u32 << 20);
    match action {
        CacheAction::Status => {
            let state = if rox_cli::xcache::enabled() {
                "on"
            } else {
                "off (ROX_CODE_CACHE=0 or --no-code-cache)"
            };
            println!("code cache: {state}");
            println!("directory:  {}", dir.display());
            println!(
                "contents:   {} files, {:.1} MiB of {:.0} MiB cap",
                files.len(),
                mib(total),
                mib(rox_cli::xcache::size_cap())
            );
            0
        }
        CacheAction::Clear => {
            let mut freed = 0u64;
            let mut failed = 0usize;
            for (path, size) in &files {
                match std::fs::remove_file(path) {
                    Ok(()) => freed += size,
                    Err(err) => {
                        failed += 1;
                        eprintln!("rox: cannot remove {}: {err}", path.display());
                    }
                }
            }
            println!(
                "removed {} files ({:.1} MiB) from {}",
                files.len() - failed,
                mib(freed),
                dir.display()
            );
            u8::from(failed > 0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cli(args: &[&str]) -> Cli {
        let matches = command()
            .try_get_matches_from(std::iter::once("rox").chain(args.iter().copied()))
            .unwrap_or_else(|error| panic!("{args:?}: {error}"));
        Cli::from_arg_matches(&matches).unwrap()
    }

    fn parse_error(args: &[&str]) -> clap::Error {
        command()
            .try_get_matches_from(std::iter::once("rox").chain(args.iter().copied()))
            .expect_err("expected a parse error")
    }

    fn env_of<'a>(vars: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            vars.iter()
                .find(|(key, _)| *key == name)
                .map(|(_, value)| value.to_string())
        }
    }

    #[test]
    fn rejects_non_elf() {
        assert!(Elf::parse(b"hello").is_err());
    }

    #[test]
    fn parses_a_fixture_if_present() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/guests/hello");
        let Ok(bytes) = std::fs::read(path) else {
            return;
        };
        let elf = Elf::parse(&bytes).unwrap();
        assert_eq!(elf.machine, 183);
        assert!(elf.entry >= 0x400000);
        assert!(elf.phdrs.iter().any(|p| p.flags & 1 != 0));
    }

    #[test]
    fn disassembles_known_words() {
        disasm_words(&["d503201f".into(), "d65f03c0".into()], Persona::baseline()).unwrap();
    }

    #[test]
    fn clap_definition_is_consistent() {
        command().debug_assert();
    }

    #[test]
    fn implicit_run_passes_guest_arguments_verbatim() {
        let parsed = cli(&[
            "--engine", "t1", "./prog", "--help", "--engine", "x", "-E", "A=1",
        ]);
        assert_eq!(parsed.options.engine, Some(Engine::T1));
        assert!(parsed.options.set_env.is_empty());
        let Some(Command::Program(argv)) = parsed.command else {
            panic!("expected an implicit run: {parsed:?}");
        };
        assert_eq!(argv, ["./prog", "--help", "--engine", "x", "-E", "A=1"]);
    }

    #[test]
    fn run_subcommand_stops_option_parsing_at_the_program() {
        let parsed = cli(&[
            "-E",
            "A=1",
            "run",
            "--persona=sve",
            "-U",
            "B",
            "./guest",
            "--persona=ignored",
            "-V",
        ]);
        let Some(Command::Run(run)) = parsed.command else {
            panic!("expected run: {parsed:?}");
        };
        assert_eq!(run.argv, ["./guest", "--persona=ignored", "-V"]);
        let options = parsed.options.merge(run.options);
        assert_eq!(options.persona, Some(PersonaChoice::Sve));
        assert_eq!(options.set_env, ["A=1"]);
        assert_eq!(options.unset_env, ["B"]);
    }

    #[test]
    fn double_dash_ends_rox_options() {
        let parsed = cli(&["run", "--cpu", "sme", "--", "--weird-name", "x"]);
        let Some(Command::Run(run)) = parsed.command else {
            panic!("expected run");
        };
        assert_eq!(run.options.persona, Some(PersonaChoice::Sme));
        assert_eq!(run.argv, ["--weird-name", "x"]);
    }

    #[test]
    fn options_parse_in_every_spelling() {
        let parsed = cli(&[
            "-L",
            "/sysroot",
            "--cpu=max",
            "--set-env",
            "X=1",
            "-UY",
            "-0",
            "name",
            "--stats",
            "--trace-syscalls",
            "--engine=interpreter",
            "p",
        ]);
        let options = parsed.options;
        assert_eq!(options.sysroot, Some(PathBuf::from("/sysroot")));
        assert_eq!(options.persona, Some(PersonaChoice::Max));
        assert_eq!(options.set_env, ["X=1"]);
        assert_eq!(options.unset_env, ["Y"]);
        assert_eq!(options.argv0.as_deref(), Some("name"));
        assert_eq!(options.stats, Some(StatsFormat::Text));
        assert!(options.strace);
        let parsed = cli(&["--stats=json", "-g", "1234", "--strace-file", "/tmp/x", "p"]);
        assert_eq!(parsed.options.stats, Some(StatsFormat::Json));
        assert_eq!(parsed.options.gdb.as_deref(), Some("1234"));
        assert_eq!(parsed.options.strace_file, Some(PathBuf::from("/tmp/x")));
        // --stats never swallows the program name.
        let parsed = cli(&["--stats", "p", "q"]);
        assert_eq!(parsed.options.stats, Some(StatsFormat::Text));
        assert_eq!(options.engine, Some(Engine::Interp));
        for (alias, engine) in [
            ("t0", Engine::Interp),
            ("jit", Engine::T1),
            ("tiered", Engine::T2),
            ("T2", Engine::T2),
            ("t2-legacy", Engine::T2Legacy),
        ] {
            let parsed = cli(&["--engine", alias, "p"]);
            assert_eq!(parsed.options.engine, Some(engine), "{alias}");
        }
    }

    #[test]
    fn usage_errors_are_reported_by_clap() {
        assert_eq!(
            parse_error(&["--engine", "fast", "p"]).kind(),
            ErrorKind::InvalidValue
        );
        let error = parse_error(&["run", "--persona=neoverse", "p"]);
        assert!(error.to_string().contains("baseline"), "{error}");
        assert_eq!(
            parse_error(&["--bogus", "p"]).kind(),
            ErrorKind::UnknownArgument
        );
        assert_eq!(parse_error(&["--help"]).kind(), ErrorKind::DisplayHelp);
        assert_eq!(
            parse_error(&["run", "--help"]).kind(),
            ErrorKind::DisplayHelp
        );
        assert_eq!(
            parse_error(&["--version"]).kind(),
            ErrorKind::DisplayVersion
        );
    }

    #[test]
    fn engine_defaults_to_tiered_t2() {
        let none: [(&str, &str); 0] = [];
        assert_eq!(
            select_engine(None, env_of(&none)).unwrap(),
            (Engine::T2, EngineSource::Default)
        );
        // ROX_T2_LEGACY alone does not change the default.
        assert_eq!(
            select_engine(None, env_of(&[("ROX_T2_LEGACY", "1")]))
                .unwrap()
                .0,
            Engine::T2
        );
    }

    #[test]
    fn engine_precedence() {
        let all = [("ROX_ENGINE", "t1"), ("ROX_T2", "1"), ("ROX_TRACE", "1")];
        assert_eq!(
            select_engine(Some(Engine::Interp), env_of(&all)).unwrap(),
            (Engine::Interp, EngineSource::Flag)
        );
        assert_eq!(
            select_engine(None, env_of(&all)).unwrap(),
            (Engine::T1, EngineSource::RoxEngine)
        );
        assert_eq!(
            select_engine(None, env_of(&all[1..])).unwrap(),
            (Engine::T2, EngineSource::Legacy)
        );
        assert_eq!(
            select_engine(None, env_of(&all[2..])).unwrap(),
            (Engine::T2, EngineSource::Default)
        );
        assert!(select_engine(None, env_of(&[("ROX_ENGINE", "fast")])).is_err());
        assert_eq!(
            select_engine(None, env_of(&[("ROX_ENGINE", "Interpreter")]))
                .unwrap()
                .0,
            Engine::Interp
        );
    }

    #[test]
    fn legacy_switches_keep_their_meaning() {
        let cases: [(&[(&str, &str)], Engine); 7] = [
            (&[("ROX_JIT", "1")], Engine::T1),
            (&[("ROX_T2", "1")], Engine::T2),
            (&[("ROX_T2", "1"), ("ROX_JIT", "1")], Engine::T2),
            (&[("ROX_JIT", "1"), ("ROX_T2", "0")], Engine::T1),
            (&[("ROX_JIT", "0"), ("ROX_T2", "0")], Engine::Interp),
            (&[("ROX_JIT", "0")], Engine::Interp),
            (&[("ROX_T2", "1"), ("ROX_T2_LEGACY", "1")], Engine::T2Legacy),
        ];
        for (vars, expected) in cases {
            assert_eq!(
                select_engine(None, env_of(vars)).unwrap(),
                (expected, EngineSource::Legacy),
                "{vars:?}"
            );
        }
        // An explicit t2 also honours ROX_T2_LEGACY.
        assert_eq!(
            select_engine(Some(Engine::T2), env_of(&[("ROX_T2_LEGACY", "1")]))
                .unwrap()
                .0,
            Engine::T2Legacy
        );
    }

    #[test]
    fn guest_environment_applies_unset_then_set() {
        let base = vec!["A=1".to_string(), "B=2".to_string(), "C=3".to_string()];
        let env = guest_environment(
            base.clone(),
            &["A=9".into(), "D=x=y".into()],
            &["B".into(), "MISSING".into()],
        )
        .unwrap();
        assert_eq!(env, ["C=3", "A=9", "D=x=y"]);
        assert!(guest_environment(base.clone(), &["NOEQUALS".into()], &[]).is_err());
        assert!(guest_environment(base.clone(), &["=1".into()], &[]).is_err());
        assert!(guest_environment(base, &[], &["A=1".into()]).is_err());
    }

    #[test]
    fn missing_program_is_not_found() {
        let error = check_program("/nonexistent/rox-guest").unwrap_err();
        assert_eq!(error.code, EXIT_NOT_FOUND);
        assert!(error.hint.is_none());
        let error = check_program("rox-no-such-guest").unwrap_err();
        assert!(error.hint.unwrap().contains("./rox-no-such-guest"));
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn host_binaries_are_named() {
        let exe = std::env::current_exe().unwrap();
        let error = check_program(exe.to_str().unwrap()).unwrap_err();
        assert_eq!(error.code, EXIT_CANNOT_RUN);
        assert!(error.message.contains("x86_64"), "{error:?}");
        assert!(error.hint.unwrap().contains("directly"));
        let error = check_program("/").unwrap_err();
        assert_eq!(error.code, EXIT_CANNOT_RUN);
    }
}

