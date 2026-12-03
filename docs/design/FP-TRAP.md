# Exact floating point through host exception traps

Status: implemented (`T1Config::fp_trap`, on by default in the user-mode CLI;
`ROX_FP_TRAP=0` is the kill switch). Code: `crates/rox-t1/src/neon.rs` (`emit_fp`),
`crates/rox-t1/src/fptrap.rs`, `crates/rox-t1/src/compiler.rs` (`call_block`,
`emit_helper_call`, `T1::fp_trap_resume`), `crates/rox-cli/src/lib.rs` (`fp_trap_hook`),
`crates/rox-linux-user/src/hostproc.rs` (the fault hook now also sees SIGFPE/SIGTRAP).

## Problem

The exact FADD/FSUB/FMUL/FDIV/FSQRT templates had to prove, per operation, that the host
instruction raised no FPSR flag beyond IXC and produced the architecture's NaN: a move to a
general register, a shift, an add and a compare-and-branch behind every scalar operation
(seven instructions behind a vector one), plus a zero-extending move of the result. The unsound
knobs `fp_no_flags`/`fp_host_nan` showed what the proof cost: about 2x on FP kernels.

## Design

Generated code runs with `MXCSR = 0x1100` (`FP_TRAP_MXCSR`): invalid, divide-by-zero,
overflow and underflow **unmasked**, denormal-operand and precision masked, round to nearest.
The fast path of a template is then the bare `v<op>` instruction, recorded as a *trap site*
together with the template's flag-exact path:

| event on the host | what the architecture needs | how it is caught |
|---|---|---|
| invalid (sNaN operand, inf-inf, 0*inf, 0/0, inf/inf, sqrt of a negative) | IOC, default NaN, sNaN priority | `#XM` trap |
| divide by zero | DZC | trap |
| overflow | OFC, IXC | trap |
| tiny result (subnormal, or underflow to zero) | UFC when inexact | trap (an unmasked underflow traps on an exact tiny result too) |
| inexact | IXC | not trapped: the block-level guard already proved `FPSR.IXC` set |
| quiet NaN operand, no sNaN | propagate the first operand's NaN | nothing: with `v<op> dst, n, m` the host picks the same NaN |
| multiply/divide result that was tiny before rounding and rounded up to the smallest normal | UFC (the host detects tininess after rounding and sees nothing) | a second, discarded `vmul r, [jit_fp_tiny]` (1 - 2^-24): it underflows, and traps, exactly when the result's magnitude is the smallest normal (binary32) or below 256 times that (binary64) |

A trap is a host SIGFPE on the faulting thread. An unmasked SSE exception is a fault that
writes no register, so the handler only has to move `RIP`: `T1::fp_trap_resume` maps the
host PC through the block's fault-site table (the same table, persistence and dead-block
handling as guest-memory fault sites; bit 0 of the recorded guest PC marks an FP site) to
the template's existing flag-exact path. That path loads the masked `MXCSR`, redoes the
operation from the untouched operands, reads the host flags, takes the helper (softfloat)
path for the cases the host computes differently, loads the trapping `MXCSR` again and
rejoins the block. No state reconstruction and no interpreter replay is involved.

### MXCSR discipline

* `call_block` (the single entry into generated code, for the translator's runner and the
  detached runners of the parallel runtime alike) saves the host `MXCSR`, loads the
  trapping word and installs `CpuState::jit_fp_tiny`; every way out of generated code
  returns there and restores both. `MXCSR` is per host thread, so parallel guest threads
  need nothing more.
* A helper call (`emit_helper_call`) loads `0x1f80` before the call and the trapping word
  after it. The SVE page probe is integer-only code and is left alone.
* The flag-exact path and the SVE FP templates run their host operations masked and restore
  the trapping word on every exit.
* The kernel resets `MXCSR` for a signal handler and restores it at `sigreturn`, so host
  signal handlers (which run Rust code) are always masked.
* Rust never runs with an exception unmasked. As a safety net the SIGFPE hook treats a trap
  at any unrecorded instruction, inside or outside generated code, as "run this one
  instruction masked": it masks the exceptions in the saved context, sets the trap flag, and
  the SIGTRAP that follows arms the traps again. That is also how every other FP template
  (compares, conversions, min/max, rounding), which were written for masked exceptions,
  keeps its exact old behaviour when one of its host instructions raises a flag.

### Guest-visible signal semantics

Nothing changes for the guest: the modelled cores never deliver FP traps, a guest SIGFPE
handler only sees `raise`/`kill`, and SIG_IGN/SIG_DFL for SIGFPE/SIGTRAP keep their meaning
(`hostproc` keeps `fault_entry` or `forward` installed and consults the hook first, as it
already did for SIGSEGV/SIGBUS).

### Trap storms

A trap costs about a microsecond. Code whose results are mostly subnormal (a decaying
filter without flush-to-zero), or that divides by zero in a loop, would trap on every
operation, where the checked templates run it at full speed. The hook therefore accounts
the time each trap takes (its own, plus a fixed allowance for the kernel's signal delivery)
and looks at every 2048 traps: when trap handling took more than a sixteenth of that
window, the trapping thread does not resume on the flag-exact path but on the site's
*leave* path (recorded in the fault-site table one byte into the site's instruction), which
writes the vector cache back and leaves through the helper-fault exit. The dispatcher runs
that instruction in T0, sees the storm flag, stops the world, drops every translation and
continues with `fp_trap` off for the rest of the process (`T1Jit::fp_trap_deopt`, the
code-cache-flush path; `t1_config` keeps it off for every later translator). The leave path
is what makes this work for a lone thread, whose chained blocks never return to the
dispatcher on their own. `ROX_FP_TRAP_STORM=0` disables the fallback; `ROX_JIT_VERBOSE`
prints `fp_traps`, `fp_trap_steps` and `fp_trap_deopts`. A storm of traps at unrecorded
instructions (signalling compares of NaNs, say) is detected the same way but has no leave
path: the fallback then waits for the thread's next return to the dispatcher.

### Vector cache: zero-extension facts and twelve slots

A scalar result must be zero above its lane, which cost a `movq`/`vinsertps` on the
dependency chain. The vector cache now records, per slot, that a register is zero above
bit 63 or bit 31 (scalar results, 8/4-byte loads); a scalar operation whose first source
has the fact computes straight into the destination's cache register (or publishes with a
plain, eliminable register move when a multiply/divide destination aliases a source).
Loop heads start without facts.

The cache had eight slots (`xmm8`..`xmm15`); `xmm4`..`xmm7` are temporaries of most
templates. A block or region whose every native template is *lean* (`Native::lean`: FP
arithmetic, FCMP/FCCMP, FCSEL, which use `xmm0`..`xmm3` on their fast paths) now gets all
twelve; the flag-exact path of the arithmetic templates, which needs `xmm4`..`xmm7`, parks
them in the red zone and restores them on every exit. Other blocks are unchanged.

## Not done / follow-ups

* The block-level `FPCR == 0 && FPSR.IXC` guard is still re-established per block (so once
  per loop iteration). Unmasking PE while `FPSR.IXC` is clear would remove the IXC half and
  make purely exact FP streams fast as well.
* FMLA/FMLS and the by-element forms still use the flag-exact sequence (and make their
  block non-lean); FCMP+branch is unchanged.
* System mode (`rox system`) has no host signal routing and keeps the checked templates.
