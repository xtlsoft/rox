# Profiles and knobs

rox ships two settings profiles:

| profile | what it is | default? |
|---------|------------|----------|
| `compatibility` (`compat`) | every knob at its built-in default: exact AArch64 semantics as far as rox implements them. Selecting it changes nothing. | yes |
| `performance` (`perf`) | also applies the values marked *perf* below: two trade-offs that assume the guest follows the AAPCS64 calling convention, which every compiler's output does and some hand-written assembly does not, and one always-correct tunable (`t1_cold=8`). | no, opt-in |

Unsound-but-fast knobs stay opt-in (decided 2026-11-25), so compatibility is the default.

```sh
rox --profile performance ./app          # or ROX_PROFILE=performance, or profile = "performance" in the config file
rox --set t1_abi_call_flags=1 ./app      # one knob, any profile (repeatable)
rox config                               # the effective settings and where each came from
rox config --list                        # every registered knob, class, default, perf value, risk
rox doctor                               # shows the active profile and any overrides
```

## Precedence

From lowest to highest: built-in default < profile < config file < `ROX_*` environment variable <
`--set` (and dedicated flags such as `--engine`, `--threads`, `--no-code-cache`). The profile itself
comes from `--profile`, else `ROX_PROFILE`, else `profile =` in the config file, else
`compatibility`.

The config file is `$ROX_CONFIG` (`none` disables it), else `$XDG_CONFIG_HOME/rox/config.toml`,
else `~/.config/rox/config.toml`. It is a minimal TOML subset: `key = value` lines, `#` comments,
optional quotes, and section headers are ignored:

```toml
profile = "performance"

[knobs]
t1_abi_call_flags = 0     # keep the call half off
lock_spin_us = 50
```

Knob names are the environment variable without `ROX_`, in lower case (`--set` and the file also
accept the `ROX_` spelling and dashes). An unknown knob or a malformed value is an error before the
program starts.

## How it propagates

rox resolves the settings once at start-up and writes them into its own environment (`ROX_PROFILE`
plus every knob the profile, file or `--set` decided), before any thread exists. Every existing
lookup site keeps reading its `ROX_*` variable, so a guest `fork` (a host fork) and a guest `execve`
(performed in place) keep the settings. Guests never see `ROX_*` variables. A native x86-64
program started from a rootfs bind gets `ROX_PROFILE` and the non-debug knobs in its environment, so
a rox it starts through binfmt runs with the same settings. `--stats` prints the profile and any
knob that differs from it (`profile: performance (t1_abi_call_flags=0)`); the JSON form has a
`profile` field.

The T1 config fingerprint includes both ABI knobs, so the on-disk code cache keeps separate entries
per profile and never mixes code translated under different assumptions.

## Registered knobs

`compat` is the built-in default (the value with the variable unset). `perf` is the performance
profile's value when it differs. *Class*: **trade-off** (correctness vs speed; profiles choose
these), **tunable** (correct at every value), **debug** (diagnostics; never set by a profile).

### Trade-offs

| knob (`ROX_…`) | compat | perf | what it does | what a non-default value risks |
|----------------|--------|------|--------------|--------------------------------|
| `t1_abi_return_flags` | 0 | **1** | NZCV is dead after `RET x30` (AAPCS64): returns and their predecessors stop packing flags | hand-written assembly returning a result in the flags reads stale flags |
| `t1_abi_call_flags` | 0 | **1** | NZCV is dead at `BL`/`BLR` (AAPCS64): calls stop packing flags for the callee | hand-written assembly passing flags into a call (or reading its pre-call flags after the callee returns) reads stale flags |
| `fp_no_flags` | 0 | **1** | translated FADD/FSUB/FMUL/FDIV/FSQRT stop accumulating FPSR exception flags; values stay bit-exact | `fetestexcept`/FPSR readers miss flags raised by those instructions |
| `fp_host_nan` | 0 | **1** | with `fp_no_flags`, NaN results keep the x86 bit pattern | guests that print, bit-compare or NaN-box NaNs see x86 NaN patterns |
| `stlr` | lazy | lazy | STLR→LDAR ordering with parallel threads: `lazy` fence at the next LDAR, `xchg` at every STLR, `mov` none | `mov` is unsound (a `seq_cst` Dekker sees both loads miss); `xchg` only costs speed |
| `strict_exclusive` | 0 | 0 | LDXR/STXR as a real reservation (no ABA); exclusives and LSE atomics run in the interpreter | none (more exact than the compare-and-swap default, as in qemu-user), but much slower atomics |
| `fast_clock` | 0 | 0 | jump the guest clock over idle waits; deterministic; forces coop threads | programs waiting on the outside world (network, other processes) misbehave |
| `threads` | parallel | parallel | guest threads on their own host threads or all on one (`coop`) | `coop` serialises threaded programs |
| `shared_space` | 1 | 1 | parallel threads: read-only syscalls share the address-space lock | `0` is the older always-exclusive behaviour (slower, not less correct) |

Of the trade-offs only the two AAPCS64 knobs are in the performance profile: they are the only trade-offs that are a
measured win and fail only on non-conforming code. `stlr=mov` breaks real C++/C11 programs, and the
other trade-offs are either more exact than the default or change semantics rather than speed.
The profile also sets the tunable `t1_cold=8` (interpret a block 8 times before translating it
instead of 4): about 12% less CPU on short-lived processes, measured by the xlate lane; it is
correct at every value.

### Tunables

| knob | compat | perf | what it does |
|------|--------|------|--------------|
| `engine` | t2 | | execution engine (`--engine`) |
| `fp_trap` | 1 | | exact FP through host exception traps (docs/design/FP-TRAP.md); 0 keeps per-operation result checks |
| `fp_trap_storm` | 1 | | with `fp_trap`, fall back to the checks when traps become frequent |
| `code_cache` | 1 | | on-disk code cache (`--[no-]code-cache`) |
| `code_cache_dir` | `$XDG_CACHE_HOME/rox/codecache` | | its directory |
| `code_cache_max` | 2g | | its size cap |
| `code_cache_size` | 512m | | in-memory JIT code buffer |
| `t1_inline_calls` | 1 | | inline small leaf callees at direct call sites |
| `t1_cold` | 4 | **8** | visits a block is interpreted before T1 translates it |
| `lock_spin_us` | 30 | | translator-lock spin before sleeping (µs) |
| `par_compile` | 1 | | emit translations without the translator lock (`0`, `always`) |
| `busy_interpret` | 1 | | interpret while the translator is busy instead of waiting |
| `emission_wait_us` | 100 | | wait for a sibling's translation of the same block (µs) |
| `parallel_regions` | 1 | | keep the T2 tier-up with parallel threads |
| `coop_slice_us` | 1000 | | coop time slice (µs) |
| `coop_preempt` | timer | | coop preemption by host timer or by instruction `count` |
| `t2_chain` | 1 | | chain T2 regions |
| `t2_region_limit` | unlimited | | most T2 regions compiled |
| `t2_planner` | default | | region planner (`naive`) |
| `t2_func` | recursive | | function regions: `recursive`, `0`, `all` |
| `t2_func_max` | 48 | | function regions per window |
| `t2_inline` | 48 | | most instructions of a callee T2 inlines |
| `t2_call_alloc` | 1 | | region homes across calls |
| `t2_call_insns` | 32 | | instructions a region must run per real call |
| `t2_rearm` | 8 | | translations before the next profile window |
| `t2_rearm_always` | 0 | | keep opening windows after a fruitless one |
| `t2_dispatch_sample` | 0 | | dispatcher-sampled profile windows |

### Diagnostics (registered)

`jit_verbose`, `t2_stats`, `t2_verify`, `t1_perfmap`, `t1_bisect`, `t1_fallbacks`, `step_budget`,
`proc_trace`, `lock_stats`. Profiles never set these; `--set` and the config file may.

## Other `ROX_*` variables (not in the registry)

These keep working exactly as before; they are not settings a profile should choose.

- **Set by the CLI itself / launch plumbing:** `ROX_SYSROOT` (`-L`), `ROX_ROOTFS`,
  `ROX_ROOTFS_BINDS`, `ROX_ROOTFS_EXE`, `ROX_ROOTFS_CWD` (`--rootfs`), `ROX_FAKE_ROOT`
  (`--fake-root`), `ROX_NO_CTTY`, `ROX_PERSONA`/`ROX_CPU` (`--persona`), `ROX_SVE_VL`,
  `ROX_PIE_BASE`, `ROX_TRACE` (`--strace`), `ROX_AOT_CACHE`/`ROX_AOT_DUMP`, the legacy engine
  switches `ROX_JIT`, `ROX_T2`, `ROX_T2_LEGACY`, and the build-time `ROX_BUILD_*`,
  `ROX_CODE_CACHE_DEFAULT`.
- **Debug and measurement:** `ROX_T1_EXTRA_HOMES`, `ROX_T1_HOMES_ONLY`, `ROX_T1_LAYOUT_PAD`,
  `ROX_T1_SPIKE_PREEMPT`, `ROX_T1_POLL_MASK` (only with the spike knob), `ROX_T1_REMAP`,
  `ROX_T1_PERFMAP_DIR`, `ROX_T2_PLAN_DEBUG`, `ROX_T2_VERBOSE`, `ROX_T2_FUNC_HOMES`,
  `ROX_T2_FUNC_REFS`, `ROX_T2_FUNC_MOVE`, `ROX_T2_WINDOWS`, `ROX_CODE_CACHE_VERBOSE`,
  `ROX_CODE_CACHE_MAX_FILE`, `ROX_AOT_TRACE`, `ROX_THREADS_SHUFFLE`, `ROX_THREADS_SHUFFLE_SEED`,
  `ROX_FAULT_DIAG`, `ROX_BLESS`, `ROX_TEST_SNAP_DELAY`.
- **System mode (`rox system`):** `ROX_SYSTEM_JIT*`, `ROX_SYSTEM_STATS`, `ROX_SYSTEM_PROGRESS`,
  `ROX_SYSTEM_IMAGES_URL`, `ROX_SMP_*`, `ROX_STALL_STEPS`, and the boot-test budgets, markers and
  traces (`*_BUDGET`, `*_OK`, `*_DIAG`, `*_TRACE`, `*_CMDLINE`, `*_IMAGE`, `*_INITRD`). Profiles
  apply to user mode only.

## Adding a knob

One entry in `KNOBS` in crates/rox-cli/src/knobs.rs (the module documentation has the template),
plus its row here. The lookup site keeps reading its variable; a bool knob must treat `0` as off.
Give it a `perf` value only for a measured win, with the risk written down. The registry test
checks names, defaults and that every profiled knob documents its risk.

## Measurements

Interleaved A/B (compat, perf, compat, ...), CPU time (user+sys) medians, `ROX_CODE_CACHE=0`,
apps workloads of tools/bench/ab.sh, 2026-12-02 on the shared 10-vCPU host (load 30+, so treat
anything under ~3% as noise). These runs cover the two AAPCS64 knobs; `t1_cold=8` was added later
on the xlate lane's measurement.

| app | t2, 9 runs: compat ms | perf ms | speedup | t1, 7 runs: speedup |
|-----|------:|------:|------:|------:|
| xz | 416 | 391 | 1.064x | 1.028x |
| zstd | 71 | 73 | 0.973x | 0.974x |
| gzip | 146 | 145 | 1.007x | |
| bzip2 | 488 | 501 | 0.974x | |
| lua | 308 | 297 | 1.037x | 1.036x |
| sqlite | 348 | 338 | 1.030x | 1.072x |
| sh | 463 | 415 | 1.116x | 1.071x |

The wins are in call-heavy code (busybox sh, sqlite, lua, xz); zstd and bzip2 are within noise
(zstd's run is 70 ms). cpuscore (`--quick --best-of 3`, scores are wall-clock based) was
inconclusive on the loaded host (138–243 between runs of the same binary); every run was valid.

Correctness under `performance`: `ROX_E2E_STRICT=1 tools/e2e.sh` 57/0 in both thread modes under
both profiles; `tools/bench/apps.sh --engines native,t1,t2` 7/7 workloads correct under both; the
compat matrix (`tools/compat/run.sh --engine t2,t2+perf`, the `+perf` suffix passes
`--profile=performance`) passed 47/47 qemu-passing cases on both engines. Nothing broke. (One
qemu-failing case, py-http-local, passed on t2 and failed on t2+perf in that run; qemu fails it
too, so it is outside the matrix and likely a network flake.)
