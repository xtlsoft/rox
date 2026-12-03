# The persistent T1 cache: bias, invalidation and the SMC contract

This note is the contract behind `rox-aot` and `ROX_AOT_CACHE` / `ROX_AOT_DUMP`. The file format
and its validation live in `crates/rox-aot/src/lib.rs`; this document is about *when a cache may be
used* and *when translated code stops being valid*.

## 1. One image, one bias

T1 translates a guest basic block into x86-64 bytes that embed **absolute** guest PCs (branch
targets, `ADR`/`ADRP` results, link-register immediates) and that are chained together with
relative jumps between their offsets inside one code cache. A persistent image therefore describes
exactly two things:

* the code cache geometry: executable-view base and capacity (blocks replay at their recorded
  offsets, so no relocation is needed);
* the guest mapping: which bytes live at which absolute guest PC.

The cache header records both, the guest side as a `GuestIdentity`:

| field | meaning |
|-------|---------|
| `hash` | FNV-1a of the main ELF file |
| `bias` | load bias the loader chose for the main image |
| `entry` | relocated entry point |
| `map_start`/`map_end` | page-aligned span of the image's `PT_LOAD` segments |

On load, `CacheFile::check_compatible` requires the current `T1` configuration fingerprint, the
persona, the guest identity and the cache geometry to match. A mismatch is a *normal fallback*
(translate from scratch, warn on stderr), never a partial import.

**Why a different bias must be rejected, not just missed.** Blocks are keyed by guest PC. If the
same image were mapped at another bias, the recorded PCs would name different bytes — and the old
PCs can still fall inside the newly mapped image, so a lookup could *hit* and execute code
generated from other instructions. Rejecting the whole image is the only sound answer; per-block
word hashes (section 2) add a second, independent guard.

**What rox does today.** The Linux user-mode loader maps every `ET_DYN` main image at
`DYN_BASE` (0x1_0000) and every `ET_EXEC` at 0, with no ASLR, so a static PIE trains and reloads
at the same bias. `ROX_PIE_BASE` names the bias a cache is expected to describe: it is validated
against the bias the loader actually chose, and a mismatch disables the cache for that run. It is
an assertion, not a way to move the loader: rox-linux-user owns the mapping decision.

## 2. Code identity: the guest word hash

Every block record carries `guest_words`, the FNV-1a hash of the guest instruction words the block
was translated from. Before importing, `CacheFile::retain_matching_words` reads the live words of
every block and drops the blocks whose hash differs, together with the dispatch entries that named
them. A block whose words cannot be read at all (page not mapped yet, or the image changed) is
dropped too: a cache is executable content and must fail closed.

This is what makes these cases safe without any extra bookkeeping:

* a guest JIT page that does not exist yet at load time (the training run's blocks are dropped);
* a shared library that changed but still loads at the same addresses (the header only fingerprints
  the main ELF);
* a guest binary that was rebuilt in place with the same size;
* a cache whose runtime layout has holes because blocks were invalidated during training.

## 3. Invalidation at run time

A cached run is still a running guest, and it may rewrite its own code. T1 exposes three
primitives:

* `T1::invalidate_range(cache, start, end)` drops every block whose guest range intersects
  `[start, end)`;
* `T1::invalidate_blocks(cache, guest_pcs)` drops exactly the named blocks;
* `T1::invalidate_all()` drops everything (the `IC IALLU` contract, same as `reset_chains`).

Both keep the code cache bytes (they are dead, not reclaimed) and rebuild every derived structure
from the survivors: the chain map (a surviving exit site whose target was dropped is restored to
its cold stub, so a chain can never jump into stale bytes), the shadow-dispatch table, the decoded
block cache, the flag summaries and the remembered refusals. The monotone caller-liveness bit is
kept: a set bit only makes an already-emitted exit pack NZCV, which is always correct.

A block that is later re-translated gets new bytes at a new offset; a dump then contains holes. The
importer replays each hole as a padding allocation, so every survivor keeps its recorded offset.

### The dispatcher's hooks (`crates/rox-cli/src/smc.rs`)

The CLI watches only blocks whose guest page is **writable**. Read-only text cannot be modified by
the guest (a store would be a host fault), so a normal program watches nothing and every hook is an
`is_empty` test — the cache's warm-start win is unaffected.

When something is watched, three triggers can drop code:

1. `IC IVAU Xt` — invalidate the 64-byte line at `Xt`. This is the architectural flush: AArch64
   requires it (plus `ISB`) before modified instructions run, and Linux EL0 executes it directly.
2. `IC IALLU`/`IC IALLUIS` — invalidate everything. rox's T0 does not decode these words (Linux
   traps them at EL0), so the dispatcher executes them itself: skip the instruction and drop every
   translation. That is exactly their architectural effect.
3. A **store executed by the T0 fallback** into a writable page that holds translated code. The
   words of every watched block are compared with guest memory after each fallback instruction and
   after each syscall (`read`, `mmap`, `mprotect`, ... can all rewrite code). This is stronger
   than the architecture requires: the guest does not even have to flush.

### The one case rox does not trap

A store executed by **T1-translated** code into a writable code page is not trapped: rox does not
write-protect guest code pages (docs/design/01 section 7). Such a store becomes visible at the
guest's next `IC IVAU`/`IC IALLU`, which the architecture requires before the new instructions
may execute, and that flush invalidates unconditionally. A guest that patches code and executes it
with no flush at all is relying on behaviour AArch64 leaves unspecified; rox follows hardware here.

### The contract, in one paragraph

> A guest may modify its own code at any time. rox invalidates translated code when the guest
> executes `IC IVAU` or `IC IALLU`, and — on the interpreter fallback path — as soon as it
> observes a store into a writable page that holds translated code. Before modified instructions
> may execute, the guest must execute the architectural flush (`IC IVAU` per line, or `IC IALLU`,
> plus `DSB`/`ISB`). A persistent cache is only a faster way to reach the same state: blocks are
> validated word for word at load, and the same invalidation runs whether the blocks came from disk
> or from translation. A dump written after such a run contains only the live blocks.

## 4. Cost and measurements

`cargo xtask aot-bench [--runs N] [--fixture NAME]` trains a cache and times whole processes
(startup, image load, cache map/validate, run, teardown), median of 11 runs:

| fixture    | T0 ms  | T1 ms  | cached ms | T1 → cached | cache KiB | warm translations |
|------------|--------|--------|-----------|-------------|-----------|-------------------|
| arith      | 3.62   | 1.31   | 1.27      | 1.03x       | 4         | 0 |
| coremark   | 178.59 | 7.52   | 5.48      | 1.37x       | 123       | 0 |
| coremark100| 880.07 | 21.34  | 19.29     | 1.11x       | 123       | 0 |
| pie_hello  | 6.49   | 11.03  | 4.67      | 2.36x       | 242       | 0 |
| pie_work   | 6.73   | 12.55  | 5.14      | 2.44x       | 268       | 0 |

Reading the table: for a small static `ET_EXEC` (`arith`) process startup dominates whatever the
cache can save. `coremark` is the compute-bound case and the cache removes T1's translation from
the measured run (+34%). The static PIE fixtures are the extreme case: loading and relocating a
glibc PIE costs more than running hello-world, and T1 additionally translates about 765 blocks, so
the warm start is over twice as fast as an uncached JIT run and still faster than the interpreter.

The SMC fixture (`target/guests/smc`, two rewrites + flush) reports `invalidations: 2,
invalidated_blocks: 2` on both the T0-compiled and the T1-compiled rewrite paths, and a trained
cache for it loads 33 of 34 blocks (the guest's JIT page does not exist at load time) and still
produces the exact interpreter output.

## 5. Controls

| variable | effect |
|----------|--------|
| `ROX_AOT_CACHE=<file>` | load a cache before the run; a bad file warns and translates |
| `ROX_AOT_DUMP=<file>` | write the live blocks after the run (also on a guest error) |
| `ROX_AOT_TRACE=1` | log every dispatcher translation (attribute a miss to a PC) |
| `ROX_PIE_BASE=<addr>` | assert the bias a cache must have been trained at |
| `ROX_JIT_VERBOSE=1` | print `JitStats` (translations, cache hits, invalidation counters) |

The *transparent* code cache (on by default; `ROX_CODE_CACHE=0` or `--no-code-cache` turns it off) is a different mechanism
built on the same block form: it needs no training run, keeps T2 on and covers forked and
exec'd processes. See docs/design/11-code-cache.md.

`ROX_*` variables are consumed by the host and are **not** passed to the guest: enabling the cache
must not change the guest's environment (and therefore its behaviour), otherwise a cached run could
take a different path than the run that trained the cache.
