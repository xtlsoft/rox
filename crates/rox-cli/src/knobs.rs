//! The knob registry and the two shipped profiles.
//!
//! rox has many `ROX_*` environment variables. Most are diagnostics; some are tunables that are
//! always safe; a few trade strict correctness for speed. This module names the ones a user may
//! want to set, says which class each is in, and resolves the effective value of every knob
//! from (lowest to highest precedence):
//!
//! 1. the built-in default (what the lookup site does when its variable is unset),
//! 2. the profile (`--profile`, `ROX_PROFILE`, or `profile =` in the config file),
//! 3. the config file (`$ROX_CONFIG`, else `$XDG_CONFIG_HOME/rox/config.toml`, else
//!    `~/.config/rox/config.toml`),
//! 4. the knob's environment variable,
//! 5. `--set name=value` on the command line.
//!
//! The resolved values are written back into the process environment ([apply]) before rox
//! starts a thread, so every existing `std::env::var("ROX_…")` lookup site sees them unchanged,
//! and a guest `fork`/`execve` (a host fork, or an exec in place) keeps them. `ROX_PROFILE` is
//! exported too. Guests never see `ROX_*` variables ([crate::guest_env]); a native x86-64
//! program started from a rootfs bind gets [exports] so a nested rox inherits the profile.
//!
//! # Profiles
//!
//! * `compatibility` (the default): every knob at its built-in default, exactly the behaviour
//!   of a rox without profiles. Nothing unsound is on.
//! * `performance`: additionally applies every non-debug knob's [Knob::perf] value: trade-offs
//!   that assume the guest follows the AAPCS64 calling convention, which compiler
//!   output does and hand-written assembly may not, plus tunables (correct at every value) measured
//!   faster. docs/PROFILES.md lists what each one risks.
//!
//! # Adding a knob
//!
//! Add one [Knob] entry to [KNOBS] (keep the table grouped by class). The lookup site keeps
//! reading its environment variable; a bool knob's site must treat `0` as off (and an unset
//! variable as [Knob::default]). Give the entry a `perf` value only for a measured win, and
//! describe the risk. Then add the row to docs/PROFILES.md. For example, an unsound-but-faster
//! variant of the libc thunks would be:
//!
//! ```text
//! Knob { name: "thunks_fast", env: "ROX_THUNKS_FAST", kind: Kind::Bool, class: Class::Tradeoff,
//!        default: "0", perf: Some("1"), help: "...", risk: "..." },
//! ```

use std::path::PathBuf;

/// What a knob is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    /// Trades strict correctness for speed (or the reverse). Profiles choose these.
    Tradeoff,
    /// A performance tunable that is correct at every value.
    Tunable,
    /// A diagnostic or measurement switch. Never set by a profile.
    Debug,
}

impl Class {
    pub fn name(self) -> &'static str {
        match self {
            Class::Tradeoff => "trade-off",
            Class::Tunable => "tunable",
            Class::Debug => "debug",
        }
    }
}

/// The values a knob accepts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `1`/`0` (also on/off, true/false, yes/no).
    Bool,
    /// A non-negative integer.
    Uint,
    /// A byte size such as `64k`, `256m` or `2g`.
    Size,
    /// One of a fixed set of words.
    Choice(&'static [&'static str]),
    /// Free text (a path, a range).
    Text,
}

/// One registered knob.
#[derive(Debug, PartialEq, Eq)]
pub struct Knob {
    /// The `--set` / config-file name: the variable without `ROX_`, in lower case.
    pub name: &'static str,
    /// The environment variable the lookup site reads.
    pub env: &'static str,
    pub kind: Kind,
    pub class: Class,
    /// The built-in default, as the lookup site behaves with the variable unset (for display;
    /// for a [Kind::Bool] it must be exactly `0` or `1`).
    pub default: &'static str,
    /// The value under the `performance` profile, when it differs from the default.
    pub perf: Option<&'static str>,
    /// One line: what the knob does.
    pub help: &'static str,
    /// What a non-default value risks (empty for none).
    pub risk: &'static str,
}

const ON_OFF: Kind = Kind::Bool;

/// Every registered knob. One entry per knob; see the module documentation.
pub static KNOBS: &[Knob] = &[
    // ---------------------------------------------------------------- correctness/speed trade-offs
    Knob {
        name: "t1_abi_return_flags",
        env: "ROX_T1_ABI_RETURN_FLAGS",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: Some("1"),
        help: "treat NZCV as dead after RET x30 (AAPCS64), dropping flag saves before returns",
        risk: "hand-written assembly that returns a result in the flags reads stale flags",
    },
    Knob {
        name: "t1_abi_call_flags",
        env: "ROX_T1_ABI_CALL_FLAGS",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: Some("1"),
        help: "treat NZCV as dead at BL/BLR (AAPCS64), dropping flag saves before calls",
        risk: "hand-written assembly that passes flags into a call reads stale flags",
    },
    Knob {
        name: "fp_trap",
        env: "ROX_FP_TRAP",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "exact FP through host exception traps: translated FADD/FSUB/FMUL/FDIV/FSQRT run unchecked and a flag-raising operation is replayed from a host SIGFPE (0: per-operation result checks)",
        risk: "",
    },
    Knob {
        name: "fp_trap_storm",
        env: "ROX_FP_TRAP_STORM",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "with fp_trap, fall back to per-operation checks when FP exception traps become frequent (subnormal-heavy code)",
        risk: "",
    },
    Knob {
        name: "fp_no_flags",
        env: "ROX_FP_NO_FLAGS",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: Some("1"),
        help: "translated FADD/FSUB/FMUL/FDIV/FSQRT stop accumulating FPSR exception flags (values stay bit-exact)",
        risk: "fetestexcept/FPSR readers miss IOC/DZC/OFC/UFC/IXC raised by those instructions",
    },
    Knob {
        name: "fp_host_nan",
        env: "ROX_FP_HOST_NAN",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: Some("1"),
        help: "with fp_no_flags, NaN results of those instructions keep the x86 bit pattern",
        risk: "guests that print, bit-compare or NaN-box NaN values see x86 NaN patterns",
    },
    Knob {
        name: "thunks",
        env: "ROX_THUNKS",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: Some("1"),
        help: "run recognised musl/glibc string and memory routines as exact native code",
        risk: "none known (exact; faults fall back to the guest code)",
    },
    Knob {
        name: "stlr",
        env: "ROX_STLR",
        kind: Kind::Choice(&["lazy", "xchg", "mov"]),
        class: Class::Tradeoff,
        default: "lazy",
        perf: None,
        help: "store-release ordering with parallel threads: lazy fence, xchg at every STLR, \
               or mov (no fence)",
        risk: "mov is unsound: a seq_cst Dekker pattern can see both loads miss both stores",
    },
    Knob {
        name: "strict_exclusive",
        env: "ROX_STRICT_EXCLUSIVE",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: None,
        help: "LDXR/STXR as a real reservation (STXR fails after any store, no ABA); \
               exclusives then run in the interpreter",
        risk: "none (more exact than the default compare-and-swap), but much slower atomics",
    },
    Knob {
        name: "fast_clock",
        env: "ROX_FAST_CLOCK",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "0",
        perf: None,
        help: "jump the guest clock over idle waits (deterministic; forces coop threads)",
        risk: "programs that wait on the outside world (network, other processes) misbehave",
    },
    Knob {
        name: "threads",
        env: "ROX_THREADS",
        kind: Kind::Choice(&["parallel", "coop"]),
        class: Class::Tradeoff,
        default: "parallel",
        perf: None,
        help: "guest threads on their own host threads (parallel) or scheduled on one (coop)",
        risk: "coop serialises threaded programs; parallel is the tested default",
    },
    Knob {
        name: "shared_space",
        env: "ROX_SHARED_SPACE",
        kind: ON_OFF,
        class: Class::Tradeoff,
        default: "1",
        perf: None,
        help: "parallel threads: syscalls that only read the address space share its lock",
        risk: "0 is the pre-§26 behaviour: every syscall takes the space lock for writing",
    },
    // ------------------------------------------------------------------- performance tunables
    Knob {
        name: "engine",
        env: "ROX_ENGINE",
        kind: Kind::Choice(&["t2", "t1", "interp"]),
        class: Class::Tunable,
        default: "t2",
        perf: None,
        help: "execution engine (same as --engine)",
        risk: "",
    },
    Knob {
        name: "code_cache",
        env: "ROX_CODE_CACHE",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "keep translated code on disk between runs (same as --[no-]code-cache)",
        risk: "",
    },
    Knob {
        name: "code_cache_dir",
        env: "ROX_CODE_CACHE_DIR",
        kind: Kind::Text,
        class: Class::Tunable,
        default: "$XDG_CACHE_HOME/rox/codecache",
        perf: None,
        help: "directory of the on-disk code cache",
        risk: "",
    },
    Knob {
        name: "code_cache_max",
        env: "ROX_CODE_CACHE_MAX",
        kind: Kind::Size,
        class: Class::Tunable,
        default: "2g",
        perf: None,
        help: "size cap of the on-disk code cache",
        risk: "",
    },
    Knob {
        name: "code_cache_size",
        env: "ROX_CODE_CACHE_SIZE",
        kind: Kind::Size,
        class: Class::Tunable,
        default: "512m",
        perf: None,
        help: "in-memory JIT code buffer (flushed when full)",
        risk: "",
    },
    Knob {
        name: "t1_inline_calls",
        env: "ROX_T1_INLINE_CALLS",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "translate small leaf callees in line at their direct call sites",
        risk: "",
    },
    Knob {
        name: "t1_cold",
        env: "ROX_T1_COLD",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "4",
        perf: Some("8"),
        help: "visits a block is interpreted before T1 translates it",
        risk: "",
    },
    Knob {
        name: "lock_spin_us",
        env: "ROX_LOCK_SPIN_US",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "30",
        perf: None,
        help: "parallel threads: longest spin on the translator lock before sleeping (µs)",
        risk: "",
    },
    Knob {
        name: "par_compile",
        env: "ROX_PAR_COMPILE",
        kind: Kind::Choice(&["1", "0", "always"]),
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "parallel threads: emit translations without the translator lock",
        risk: "",
    },
    Knob {
        name: "busy_interpret",
        env: "ROX_BUSY_INTERPRET",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "parallel threads: interpret while the translator is busy instead of waiting",
        risk: "",
    },
    Knob {
        name: "emission_wait_us",
        env: "ROX_EMISSION_WAIT_US",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "100",
        perf: None,
        help: "parallel threads: how long to wait for a sibling's translation of a block (µs)",
        risk: "",
    },
    Knob {
        name: "parallel_regions",
        env: "ROX_PARALLEL_REGIONS",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "parallel threads: keep the T2 tier-up",
        risk: "",
    },
    Knob {
        name: "coop_slice_us",
        env: "ROX_COOP_SLICE_US",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "1000",
        perf: None,
        help: "coop threads: time slice of a compute-bound thread (µs)",
        risk: "",
    },
    Knob {
        name: "coop_preempt",
        env: "ROX_COOP_PREEMPT",
        kind: Kind::Choice(&["timer", "count"]),
        class: Class::Tunable,
        default: "timer",
        perf: None,
        help: "coop threads: preempt by host timer or by retired-instruction count",
        risk: "",
    },
    Knob {
        name: "t2_chain",
        env: "ROX_T2_CHAIN",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "chain T2 regions to each other",
        risk: "",
    },
    Knob {
        name: "t2_region_limit",
        env: "ROX_T2_REGION_LIMIT",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "unlimited",
        perf: None,
        help: "most T2 regions compiled (0: none)",
        risk: "",
    },
    Knob {
        name: "t2_planner",
        env: "ROX_T2_PLANNER",
        kind: Kind::Choice(&["default", "naive"]),
        class: Class::Tunable,
        default: "default",
        perf: None,
        help: "T2 region planner",
        risk: "",
    },
    Knob {
        name: "t2_func",
        env: "ROX_T2_FUNC",
        kind: Kind::Choice(&["recursive", "0", "all"]),
        class: Class::Tunable,
        default: "recursive",
        perf: None,
        help: "which function regions T2 compiles",
        risk: "",
    },
    Knob {
        name: "t2_func_max",
        env: "ROX_T2_FUNC_MAX",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "48",
        perf: None,
        help: "function regions per profile window",
        risk: "",
    },
    Knob {
        name: "t2_inline",
        env: "ROX_T2_INLINE",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "48",
        perf: None,
        help: "most guest instructions of a callee T2 inlines (0: none)",
        risk: "",
    },
    Knob {
        name: "t2_call_alloc",
        env: "ROX_T2_CALL_ALLOC",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "1",
        perf: None,
        help: "allocate region homes across calls",
        risk: "",
    },
    Knob {
        name: "t2_call_insns",
        env: "ROX_T2_CALL_INSNS",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "32",
        perf: None,
        help: "guest instructions a region must run per real call it makes",
        risk: "",
    },
    Knob {
        name: "t2_rearm",
        env: "ROX_T2_REARM",
        kind: Kind::Uint,
        class: Class::Tunable,
        default: "8",
        perf: None,
        help: "new translations before the next profile window opens",
        risk: "",
    },
    Knob {
        name: "t2_rearm_always",
        env: "ROX_T2_REARM_ALWAYS",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "0",
        perf: None,
        help: "keep opening profile windows after a fruitless one",
        risk: "",
    },
    Knob {
        name: "t2_dispatch_sample",
        env: "ROX_T2_DISPATCH_SAMPLE",
        kind: ON_OFF,
        class: Class::Tunable,
        default: "0",
        perf: None,
        help: "open profile windows from dispatcher samples too",
        risk: "",
    },
    // ---------------------------------------------------------------- diagnostics (never profiled)
    Knob {
        name: "jit_verbose",
        env: "ROX_JIT_VERBOSE",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "print JIT statistics at exit",
        risk: "",
    },
    Knob {
        name: "t2_stats",
        env: "ROX_T2_STATS",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "print tier-up statistics at exit",
        risk: "",
    },
    Knob {
        name: "t2_verify",
        env: "ROX_T2_VERIFY",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "re-verify every T2 region against the interpreter",
        risk: "",
    },
    Knob {
        name: "t1_perfmap",
        env: "ROX_T1_PERFMAP",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "write /tmp/perf-<pid>.map for perf",
        risk: "",
    },
    Knob {
        name: "t1_bisect",
        env: "ROX_T1_BISECT",
        kind: Kind::Text,
        class: Class::Debug,
        default: "",
        perf: None,
        help: "translate only blocks whose entry is in <lo>-<hi> (hex PCs)",
        risk: "",
    },
    Knob {
        name: "t1_fallbacks",
        env: "ROX_T1_FALLBACKS",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "log instructions T1 refuses",
        risk: "",
    },
    Knob {
        name: "step_budget",
        env: "ROX_STEP_BUDGET",
        kind: Kind::Uint,
        class: Class::Debug,
        default: "unlimited",
        perf: None,
        help: "fail after N guest instructions",
        risk: "",
    },
    Knob {
        name: "proc_trace",
        env: "ROX_PROC_TRACE",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "log guest fork/exec/exit events",
        risk: "",
    },
    Knob {
        name: "lock_stats",
        env: "ROX_LOCK_STATS",
        kind: ON_OFF,
        class: Class::Debug,
        default: "0",
        perf: None,
        help: "parallel threads: time the translator and process locks",
        risk: "",
    },
];

/// The environment variable naming the profile.
pub const PROFILE_ENV: &str = "ROX_PROFILE";
/// The environment variable naming the config file (`none` or empty: no file).
pub const CONFIG_ENV: &str = "ROX_CONFIG";

/// A shipped profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Every knob at its built-in default (the default profile).
    #[default]
    Compatibility,
    /// Also every measured-win knob ([Knob::perf]).
    Performance,
}

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Compatibility => "compatibility",
            Profile::Performance => "performance",
        }
    }

    /// Parse a profile name (`compat` and `perf` are accepted).
    pub fn parse(text: &str) -> Result<Profile, String> {
        match text.trim().to_ascii_lowercase().as_str() {
            "compatibility" | "compat" | "default" | "" => Ok(Profile::Compatibility),
            "performance" | "perf" | "fast" => Ok(Profile::Performance),
            other => Err(format!(
                "unknown profile '{other}' (expected compatibility or performance)"
            )),
        }
    }

    /// The value this profile gives `knob`, or None for the built-in default.
    pub fn value(self, knob: &Knob) -> Option<&'static str> {
        match self {
            Profile::Compatibility => None,
            Profile::Performance => knob.perf.filter(|_| knob.class != Class::Debug),
        }
    }
}

/// Where an effective value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Source {
    Default,
    Profile,
    File,
    Env,
    Flag,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Default => "default",
            Source::Profile => "profile",
            Source::File => "file",
            Source::Env => "env",
            Source::Flag => "flag",
        }
    }
}

/// Find a knob by `--set` name, by environment variable, or by either spelled with dashes or
/// in another case.
pub fn find(name: &str) -> Option<&'static Knob> {
    let key = name.trim().to_ascii_lowercase().replace('-', "_");
    let key = key.strip_prefix("rox_").unwrap_or(&key);
    KNOBS.iter().find(|knob| knob.name == key)
}

/// Check and normalise a value for `knob` (a bool becomes `1` or `0`).
pub fn normalise(knob: &Knob, value: &str) -> Result<String, String> {
    let value = value.trim();
    let bad = |expected: &str| Err(format!("{}={value}: expected {expected}", knob.name));
    match knob.kind {
        Kind::Bool => match value.to_ascii_lowercase().as_str() {
            "1" | "on" | "true" | "yes" => Ok("1".into()),
            "0" | "off" | "false" | "no" => Ok("0".into()),
            _ => bad("1 or 0"),
        },
        Kind::Uint => match value.parse::<u64>() {
            Ok(_) => Ok(value.into()),
            Err(_) => bad("a non-negative integer"),
        },
        Kind::Size => match crate::parse_size(value) {
            Some(_) => Ok(value.into()),
            None => bad("a size such as 64k, 256m or 2g"),
        },
        Kind::Choice(words) => match words.iter().find(|word| word.eq_ignore_ascii_case(value)) {
            Some(word) => Ok((*word).into()),
            None => bad(&words.join(", ")),
        },
        Kind::Text => Ok(value.into()),
    }
}

/// A parsed config file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConfigFile {
    pub path: PathBuf,
    pub profile: Option<Profile>,
    /// Knob entries in file order, already checked and normalised.
    pub values: Vec<(&'static Knob, String)>,
}

impl ConfigFile {
    /// Parse `key = value` lines. `#` starts a comment, values may be quoted, and a `[section]`
    /// header is ignored, so the file is also valid TOML.
    pub fn parse(path: PathBuf, text: &str) -> Result<ConfigFile, String> {
        let mut file = ConfigFile {
            path,
            ..ConfigFile::default()
        };
        for (number, raw) in text.lines().enumerate() {
            let line = strip_comment(raw).trim();
            if line.is_empty() || (line.starts_with('[') && line.ends_with(']')) {
                continue;
            }
            let at = || format!("{}:{}", file.path.display(), number + 1);
            let Some((key, value)) = line.split_once('=') else {
                return Err(format!("{}: expected key = value", at()));
            };
            let key = key.trim();
            let value = unquote(value.trim());
            if key == "profile" {
                file.profile = Some(Profile::parse(value).map_err(|e| format!("{}: {e}", at()))?);
                continue;
            }
            let Some(knob) = find(key) else {
                return Err(format!(
                    "{}: unknown knob '{key}' (see `rox config --list`)",
                    at()
                ));
            };
            let value = normalise(knob, value).map_err(|e| format!("{}: {e}", at()))?;
            file.values.push((knob, value));
        }
        Ok(file)
    }

    /// The config file this process uses, if any: `$ROX_CONFIG`, else
    /// `$XDG_CONFIG_HOME/rox/config.toml`, else `$HOME/.config/rox/config.toml`.
    pub fn locate(env: &dyn Fn(&str) -> Option<String>) -> Option<PathBuf> {
        if let Some(path) = env(CONFIG_ENV) {
            return match path.as_str() {
                "" | "none" => None,
                _ => Some(PathBuf::from(path)),
            };
        }
        let base = env("XDG_CONFIG_HOME")
            .filter(|dir| dir.starts_with('/'))
            .map(PathBuf::from)
            .or_else(|| {
                env("HOME")
                    .filter(|dir| !dir.is_empty())
                    .map(|home| PathBuf::from(home).join(".config"))
            })?;
        Some(base.join("rox/config.toml"))
    }

    /// Read the config file, if there is one. An explicit `$ROX_CONFIG` that cannot be read is
    /// an error; a default file that is missing or unreadable (a `HOME` this user cannot enter,
    /// as under sudo or a compat chroot) is silently absent. A file that is read but malformed
    /// is always an error.
    pub fn load(env: &dyn Fn(&str) -> Option<String>) -> Result<Option<ConfigFile>, String> {
        let Some(path) = Self::locate(env) else {
            return Ok(None);
        };
        match std::fs::read_to_string(&path) {
            Ok(text) => Self::parse(path, &text).map(Some),
            Err(_) if env(CONFIG_ENV).is_none() => Ok(None),
            Err(error) => Err(format!("{}: {error}", path.display())),
        }
    }
}

fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (at, ch) in line.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..at],
            _ => {}
        }
    }
    line
}

fn unquote(value: &str) -> &str {
    value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .or_else(|| {
            value
                .strip_prefix('\'')
                .and_then(|rest| rest.strip_suffix('\''))
        })
        .unwrap_or(value)
}

/// Parse one `--set name=value` argument.
pub fn parse_set(arg: &str) -> Result<(&'static Knob, String), String> {
    let Some((name, value)) = arg.split_once('=') else {
        return Err(format!("--set {arg}: expected NAME=VALUE"));
    };
    let Some(knob) = find(name) else {
        return Err(format!(
            "--set {arg}: unknown knob '{}' (see `rox config --list`)",
            name.trim()
        ));
    };
    Ok((knob, normalise(knob, value)?))
}

/// One knob's effective value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Setting {
    pub knob: &'static Knob,
    /// None: the built-in default (the variable stays unset).
    pub value: Option<String>,
    pub source: Source,
}

impl Setting {
    /// The value to display: the explicit value or the built-in default.
    pub fn shown(&self) -> &str {
        self.value.as_deref().unwrap_or(self.knob.default)
    }
}

/// The effective profile and every knob.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub profile: Profile,
    pub profile_source: Source,
    pub config: Option<PathBuf>,
    pub settings: Vec<Setting>,
}

/// The command-line half of the inputs.
#[derive(Clone, Debug, Default)]
pub struct Flags {
    pub profile: Option<Profile>,
    /// `--set` arguments, in order (a later one wins).
    pub sets: Vec<String>,
}

/// Resolve every knob from the command line, the environment and the config file.
pub fn resolve(
    flags: &Flags,
    env: &dyn Fn(&str) -> Option<String>,
    file: Option<&ConfigFile>,
) -> Result<Resolved, String> {
    let (profile, profile_source) = if let Some(profile) = flags.profile {
        (profile, Source::Flag)
    } else if let Some(name) = env(PROFILE_ENV).filter(|name| !name.is_empty()) {
        (
            Profile::parse(&name).map_err(|e| format!("{PROFILE_ENV}: {e}"))?,
            Source::Env,
        )
    } else if let Some(profile) = file.and_then(|file| file.profile) {
        (profile, Source::File)
    } else {
        (Profile::Compatibility, Source::Default)
    };
    let mut sets = Vec::new();
    for arg in &flags.sets {
        sets.push(parse_set(arg)?);
    }
    let settings = KNOBS
        .iter()
        .map(|knob| {
            let mut setting = Setting {
                knob,
                value: None,
                source: Source::Default,
            };
            if let Some(value) = profile.value(knob) {
                setting.value = Some(value.into());
                setting.source = Source::Profile;
            }
            if let Some((_, value)) = file
                .into_iter()
                .flat_map(|file| file.values.iter())
                .rfind(|(k, _)| std::ptr::eq(*k, knob))
            {
                setting.value = Some(value.clone());
                setting.source = Source::File;
            }
            if let Some(value) = env(knob.env) {
                setting.value = Some(value);
                setting.source = Source::Env;
            }
            if let Some((_, value)) = sets.iter().rfind(|(k, _)| std::ptr::eq(*k, knob)) {
                setting.value = Some(value.clone());
                setting.source = Source::Flag;
            }
            setting
        })
        .collect();
    Ok(Resolved {
        profile,
        profile_source,
        config: file.map(|file| file.path.clone()),
        settings,
    })
}

/// The environment changes [apply] makes: `(variable, Some(value))` to set, `None` to remove.
pub fn env_changes(resolved: &Resolved) -> Vec<(&'static str, Option<String>)> {
    let mut changes = vec![(PROFILE_ENV, Some(resolved.profile.name().to_string()))];
    for setting in &resolved.settings {
        if matches!(setting.source, Source::Default | Source::Env) {
            continue;
        }
        // A bool at its default is written as an unset variable (some diagnostic sites test
        // presence), unless the profile sets it: a child rox re-applies the exported profile,
        // so the override must stay explicit.
        let knob = setting.knob;
        let value = setting.value.clone().filter(|value| {
            !(knob.kind == Kind::Bool
                && value == knob.default
                && resolved.profile.value(knob).is_none())
        });
        changes.push((knob.env, value));
    }
    changes
}

/// Export the resolved profile and knobs to this process's environment.
///
/// # Safety
///
/// Call before rox starts any thread: it writes the process environment.
pub unsafe fn apply(resolved: &Resolved) {
    for (name, value) in env_changes(resolved) {
        // SAFETY: the caller guarantees no other thread reads the environment.
        unsafe {
            match value {
                Some(value) => std::env::set_var(name, value),
                None => std::env::remove_var(name),
            }
        }
    }
}

/// Resolve from the real environment and config file and [apply] the result.
///
/// # Safety
///
/// As for [apply].
pub unsafe fn init(flags: &Flags) -> Result<Resolved, String> {
    let env = |name: &str| std::env::var(name).ok();
    let file = ConfigFile::load(&env)?;
    let resolved = resolve(flags, &env, file.as_ref())?;
    // SAFETY: forwarded from the caller.
    unsafe { apply(&resolved) };
    Ok(resolved)
}

/// The active profile, as exported by [apply] (compatibility when nothing was exported).
pub fn active_profile() -> Profile {
    std::env::var(PROFILE_ENV)
        .ok()
        .and_then(|name| Profile::parse(&name).ok())
        .unwrap_or_default()
}

/// The non-debug knobs whose environment value differs from what the active profile gives them,
/// as `name=value`.
pub fn overrides() -> Vec<String> {
    let profile = active_profile();
    KNOBS
        .iter()
        .filter(|knob| knob.class != Class::Debug)
        .filter_map(|knob| {
            let value = std::env::var(knob.env).unwrap_or_else(|_| knob.default.to_string());
            let expected = profile.value(knob).unwrap_or(knob.default);
            (value != expected).then(|| format!("{}={value}", knob.name))
        })
        .collect()
}

/// One line for `--stats` and `rox doctor`: the profile and its overrides.
pub fn summary() -> String {
    let overrides = overrides();
    if overrides.is_empty() {
        active_profile().name().to_string()
    } else {
        format!("{} ({})", active_profile().name(), overrides.join(", "))
    }
}

/// `VAR=value` entries for a native program's environment, so that a rox it starts (through
/// binfmt) runs with the same profile and knobs.
pub fn exports() -> Vec<String> {
    std::iter::once(PROFILE_ENV)
        .chain(
            KNOBS
                .iter()
                .filter(|knob| knob.class != Class::Debug)
                .map(|knob| knob.env),
        )
        .filter_map(|name| {
            std::env::var(name)
                .ok()
                .map(|value| format!("{name}={value}"))
        })
        .collect()
}

/// The `rox config` report: the profile and every non-debug knob (plus any debug knob that is
/// set) with its value and source.
pub fn render(resolved: &Resolved) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(
        out,
        "profile: {} ({})",
        resolved.profile.name(),
        resolved.profile_source.name()
    );
    let _ = writeln!(
        out,
        "config:  {}",
        resolved
            .config
            .as_ref()
            .map_or("none".to_string(), |path| path.display().to_string())
    );
    let width = KNOBS.iter().map(|knob| knob.name.len()).max().unwrap_or(0);
    for setting in &resolved.settings {
        if setting.knob.class == Class::Debug && setting.source == Source::Default {
            continue;
        }
        let _ = writeln!(
            out,
            "  {:<width$}  {:<14} {:<8} {}",
            setting.knob.name,
            setting.shown(),
            setting.source.name(),
            setting.knob.class.name(),
        );
    }
    out
}

/// The `rox config --list` report: every knob with its class, values and description.
pub fn render_list() -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for class in [Class::Tradeoff, Class::Tunable, Class::Debug] {
        let _ = writeln!(out, "{}:", class.name());
        for knob in KNOBS.iter().filter(|knob| knob.class == class) {
            let perf = knob
                .perf
                .map_or(String::new(), |value| format!(", performance {value}"));
            let _ = writeln!(
                out,
                "  {} ({}, default {}{perf})\n      {}",
                knob.name, knob.env, knob.default, knob.help
            );
            if !knob.risk.is_empty() {
                let _ = writeln!(out, "      risk: {}", knob.risk);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    fn get<'a>(resolved: &'a Resolved, name: &str) -> &'a Setting {
        resolved
            .settings
            .iter()
            .find(|setting| setting.knob.name == name)
            .unwrap()
    }

    #[test]
    fn the_registry_is_well_formed() {
        let mut names = std::collections::HashSet::new();
        for knob in KNOBS {
            assert!(names.insert(knob.name), "duplicate {}", knob.name);
            assert_eq!(
                format!("rox_{}", knob.name),
                knob.env.to_ascii_lowercase(),
                "{}: the name is the variable without ROX_",
                knob.name
            );
            if knob.kind == Kind::Bool {
                assert!(matches!(knob.default, "0" | "1"), "{}", knob.name);
            }
            if let Some(perf) = knob.perf {
                assert_ne!(
                    knob.class,
                    Class::Debug,
                    "{}: diagnostics are never profiled",
                    knob.name
                );
                assert_eq!(normalise(knob, perf).as_deref(), Ok(perf), "{}", knob.name);
                assert!(
                    knob.class == Class::Tunable || !knob.risk.is_empty(),
                    "{}: a profiled knob documents its risk",
                    knob.name
                );
            }
            if let Kind::Choice(words) = knob.kind {
                assert!(words.contains(&knob.default), "{}", knob.name);
            }
        }
    }

    #[test]
    fn compatibility_is_exactly_the_built_in_defaults() {
        let resolved = resolve(&Flags::default(), &env_of(&[]), None).unwrap();
        assert_eq!(resolved.profile, Profile::Compatibility);
        assert_eq!(resolved.profile_source, Source::Default);
        assert!(
            resolved
                .settings
                .iter()
                .all(|s| s.source == Source::Default && s.value.is_none())
        );
        // Only ROX_PROFILE is exported.
        assert_eq!(
            env_changes(&resolved),
            vec![(PROFILE_ENV, Some("compatibility".to_string()))]
        );
    }

    #[test]
    fn performance_turns_on_the_abi_flag_knobs() {
        let flags = Flags {
            profile: Some(Profile::Performance),
            sets: vec![],
        };
        let resolved = resolve(&flags, &env_of(&[]), None).unwrap();
        for name in ["t1_abi_return_flags", "t1_abi_call_flags"] {
            let setting = get(&resolved, name);
            assert_eq!(setting.value.as_deref(), Some("1"), "{name}");
            assert_eq!(setting.source, Source::Profile);
        }
        assert_eq!(get(&resolved, "stlr").source, Source::Default);
        let changes = env_changes(&resolved);
        assert!(changes.contains(&("ROX_T1_ABI_CALL_FLAGS", Some("1".into()))));
        assert!(changes.contains(&(PROFILE_ENV, Some("performance".into()))));
    }

    #[test]
    fn precedence_is_default_profile_file_env_flag() {
        let file = ConfigFile::parse(
            PathBuf::from("/c.toml"),
            "profile = \"performance\"\n[knobs]\nt1_abi_call_flags = 0 # off\nlock_spin_us = 7\nt1_cold = 3\nt2_inline = 5\n",
        )
        .unwrap();
        let env = env_of(&[("ROX_LOCK_SPIN_US", "9"), ("ROX_T1_COLD", "4")]);
        let flags = Flags {
            profile: None,
            sets: vec!["t1-cold=5".into(), "ROX_T2_INLINE=6".into()],
        };
        let resolved = resolve(&flags, &env, Some(&file)).unwrap();
        assert_eq!(resolved.profile, Profile::Performance);
        assert_eq!(resolved.profile_source, Source::File);
        let check = |name: &str, value: &str, source: Source| {
            let setting = get(&resolved, name);
            assert_eq!((setting.shown(), setting.source), (value, source), "{name}");
        };
        check("t1_abi_return_flags", "1", Source::Profile);
        check("t1_abi_call_flags", "0", Source::File);
        check("lock_spin_us", "9", Source::Env);
        check("t1_cold", "5", Source::Flag);
        check("t2_inline", "6", Source::Flag);
        check("stlr", "lazy", Source::Default);
        let changes = env_changes(&resolved);
        // A bool knob the profile turns on stays explicit when the file turns it off, so a
        // child that re-applies the profile keeps it off.
        assert!(changes.contains(&("ROX_T1_ABI_CALL_FLAGS", Some("0".into()))));
        assert!(changes.contains(&("ROX_T1_COLD", Some("5".into()))));
        assert!(!changes.iter().any(|(name, _)| *name == "ROX_LOCK_SPIN_US"));
    }

    #[test]
    fn a_diagnostic_switched_off_is_removed_from_the_environment() {
        let flags = Flags {
            profile: None,
            sets: vec!["jit_verbose=0".into(), "proc_trace=1".into()],
        };
        let resolved = resolve(&flags, &env_of(&[("ROX_JIT_VERBOSE", "1")]), None).unwrap();
        let changes = env_changes(&resolved);
        assert!(changes.contains(&("ROX_JIT_VERBOSE", None)), "{changes:?}");
        assert!(
            changes.contains(&("ROX_PROC_TRACE", Some("1".into()))),
            "{changes:?}"
        );
    }

    #[test]
    fn the_profile_flag_beats_the_env_which_beats_the_file() {
        let file = ConfigFile::parse(PathBuf::from("/c"), "profile = perf").unwrap();
        let env = env_of(&[(PROFILE_ENV, "compat")]);
        let resolved = resolve(&Flags::default(), &env, Some(&file)).unwrap();
        assert_eq!(
            (resolved.profile, resolved.profile_source),
            (Profile::Compatibility, Source::Env)
        );
        let flags = Flags {
            profile: Some(Profile::Performance),
            sets: vec![],
        };
        let resolved = resolve(&flags, &env, Some(&file)).unwrap();
        assert_eq!(
            (resolved.profile, resolved.profile_source),
            (Profile::Performance, Source::Flag)
        );
    }

    #[test]
    fn bad_input_is_reported() {
        assert!(Profile::parse("turbo").is_err());
        assert!(parse_set("t1_abi_call_flags").is_err());
        assert!(
            parse_set("nonsense=1")
                .unwrap_err()
                .contains("unknown knob")
        );
        assert!(parse_set("t1_abi_call_flags=maybe").is_err());
        assert!(parse_set("stlr=fence").is_err());
        assert!(parse_set("lock_spin_us=-1").is_err());
        assert!(parse_set("code_cache_size=12q").is_err());
        assert_eq!(parse_set("t1_abi_call_flags=on").unwrap().1, "1");
        assert_eq!(parse_set("STLR=XCHG").unwrap().1, "xchg");
        assert!(ConfigFile::parse(PathBuf::from("/c"), "what").is_err());
        assert!(ConfigFile::parse(PathBuf::from("/c"), "bogus = 1").is_err());
        let env = env_of(&[(PROFILE_ENV, "bogus")]);
        assert!(resolve(&Flags::default(), &env, None).is_err());
    }

    #[test]
    fn the_config_file_is_found_in_the_xdg_locations() {
        let env = env_of(&[("XDG_CONFIG_HOME", "/x"), ("HOME", "/h")]);
        assert_eq!(
            ConfigFile::locate(&env),
            Some(PathBuf::from("/x/rox/config.toml"))
        );
        let env = env_of(&[("HOME", "/h")]);
        assert_eq!(
            ConfigFile::locate(&env),
            Some(PathBuf::from("/h/.config/rox/config.toml"))
        );
        let env = env_of(&[("HOME", "/h"), (CONFIG_ENV, "/etc/rox.toml")]);
        assert_eq!(
            ConfigFile::locate(&env),
            Some(PathBuf::from("/etc/rox.toml"))
        );
        let env = env_of(&[("HOME", "/h"), (CONFIG_ENV, "none")]);
        assert_eq!(ConfigFile::locate(&env), None);
        // An explicit file that does not exist is an error; an unreadable default is absent.
        let env = env_of(&[(CONFIG_ENV, "/nonexistent/rox.toml")]);
        assert!(ConfigFile::load(&env).is_err());
        let env = env_of(&[("XDG_CONFIG_HOME", "/proc/self/mem/x")]);
        assert_eq!(ConfigFile::load(&env), Ok(None));
    }
}
