# 11 — The transparent code cache (on by default; `ROX_CODE_CACHE=0`, `--no-code-cache`)

Status: implemented, **on by default** since 2026-11-28 (`crates/rox-cli/src/xcache.rs`).
Numbers and the default decision are in section 10; `rox cache` shows and clears it.

`go build` spends about 20% of its CPU translating: each of its 107 tool processes starts cold
and translates 29–50 k blocks of the same two binaries (PARALLEL-THREADS.md §19). gcc, make and
shell pipelines have the same shape. The transparent cache keeps translated T1 code on disk,
keyed by the executable, and replays it in every later process that runs the same program:
at start, after `execve`, in a fork child, and when the translator changes configuration.

It is not `rox aot` with another trigger. `rox aot` imports a whole image before the first
instruction, which costs time in proportion to the file (220 ms for the 88 k blocks the Go
compiler's file grows to, half of what the translation it replaces costs), turns T2 off, and
refuses a process that forked or exec'd. The transparent cache shares its building blocks
(the translator's persistent block form, the image identities, the per-block guest word hash,
replay at recorded cache offsets) and differs in the three places that matter here: blocks are
replayed **on demand**, T2 stays on, and every process of a tree takes part.

## 1. What is cached, and under which key

One file per *(main executable, translator configuration)*:

```
$ROX_CODE_CACHE_DIR | $XDG_CACHE_HOME/rox/codecache | ~/.cache/rox/codecache
    <exe key 16 hex>-<config fingerprint 16 hex>.roxcc
```

* **exe key**: FNV-1a over the main image's *stat identity* (device, inode, size, mtime and
  ctime in nanoseconds), its load bias and span, the persona (every field, through its `Debug`
  form), the code cache's base and capacity, and the file format version.
* **config fingerprint**: `T1Config::fingerprint()`, which folds `CODEGEN_VERSION`, the
  register map, every codegen switch and host AES-NI. The solo translator, the cooperative
  threaded one (polls), the bounded one (timers) and the parallel one (`xchg` store-release)
  have different fingerprints and therefore different files; a Go tool writes its short solo
  phase to one file and its threaded phase to another.

The file holds T1 blocks of every *identified image* the process mapped: the main executable,
the program interpreter and each shared library. A block outside every identified image (a
guest JIT's buffer, anonymous memory, a file rox could not identify) is never written, and
neither is a block on a page that is writable when the file is written or when the block would
be replayed. Only file-backed code is cached.

**Stat identity instead of a content hash.** `rox aot` hashes each ELF file byte by byte, which
costs 20 ms for a Go tool and would be paid by every process. The transparent cache uses the
file's stat identity as the image hash, and each block still carries the FNV of the guest words
it was translated from, checked against live guest memory before the block is replayed. The
image identity carries the cross-block facts (flag liveness looks at a block's direct
successors, a paired call embeds its callee's entry); the word hash is the content check. To
close the timestamp race (a file rewritten in place twice within one clock tick), a file whose
mtime or ctime is less than two seconds old has no identity at all: nothing is replayed for it
and nothing of it is saved. A program that is built and run at once is therefore cached from
its second run on.

## 2. PIE, ASLR and the code cache base

rox's loader maps `ET_DYN` at a fixed base and guest `mmap` is deterministic, so the same
program loads its libraries at the same addresses run after run. The file records each image's
identity, bias and span, and a block is replayed only when the live image that contains its PC
is exactly the recorded one; a library that lands elsewhere (or was replaced) is translated,
and the next save records it. Bias-independent relocation is not implemented: generated code
embeds absolute guest PCs.

Blocks replay at their recorded offsets in the code cache, which sits at a fixed host address
(a paired call embeds its callee's cache address). The key includes base and capacity, so a
process whose cache landed elsewhere, or that runs with another `ROX_CODE_CACHE_SIZE`, uses
another file. Generated code names no other host address (helpers, tables and the profile
counters are reached through the call frame), so a file is valid in any rox process with the
same fingerprint.

## 3. The file: an index searched in place

```
header     magic, version, cache base and capacity, config fingerprint, persona hash,
           block/image/window counts, layout end, checksum of header + meta
index      block count * { guest pc, record offset }, ascending guest pc
meta       image table, tier-up profile windows
records    per block: checksum, guest pc, cache offset, lengths, guest word hash, kind,
           image index, paired callee, exit sites, fault sites, code
```

The file is mapped. Opening it validates the header and the small meta section and nothing
else; the index is binary-searched where it lies and each record is checked (bounds, checksum,
guest PC) when it is used. Opening therefore costs the same whatever the file's size, a process
reads only the records of the blocks it runs, and the page cache shares the rest between the
processes of a build.

## 4. Generations: open, replay, save

A *generation* is the life of one translator configuration over an empty code cache. A new one
starts at process start, after `execve`, in a fork child (which must give up the parent's shared
cache mapping), when the dispatcher changes configuration (first thread: polls; an armed timer:
the bounded form; the parallel runtime's takeover), and after a full flush (that one runs
without a file).

* **Open**: at the first dispatcher miss of a generation, while the cache is still empty. The
  file's layout (`[0, layout end)`) is reserved, so its blocks keep their recorded offsets and
  everything translated from now on lands behind them.
* **Replay**: a dispatcher miss asks the file before it interprets or translates. A block is
  replayed when its image is live as recorded, its guest words hash to the recorded value, its
  pages are not writable, and the callee whose entry it embeds was replayed from the file too
  (it is fetched first). The block is copied to its offset and published like a translation:
  chain sites, dispatch table, fault sites, code watch. In the parallel runtime this happens
  under the translator lock, exactly where a translation would, and writes only bytes no thread
  runs yet. A library that is not mapped yet needs no special case: its blocks are asked for
  when execution reaches them.
* **Save**: when a generation ends (process exit, before an `execve`, before a configuration
  change) and translated enough: at least 16 new blocks and at least 1/32 of the file's. The
  new file is the generation's live blocks plus every record of the old file it did not replay
  (unless a different image now lives where that record's image was), so a file grows towards
  the union of the paths its processes took. A process killed by a signal does not save.

## 5. T2 regions and the profile

Regions are not cached; the decision that made them is. When a tier-up window promotes hot
code, the cache records the window: its entry counts, the guest extent of each counted block
and the entry PCs of the regions it produced. A save keeps the windows (at most 16 per file)
and leaves the region entry PCs without a block.

A later process that reaches such a PC misses in the dispatcher, and the miss replays the
window: the tier-up plans and compiles the regions again from the recorded counts and the
guest's own instructions. No counting happens, the regions exist from the first entry instead
of after the first million block entries, and nothing compiled depends on the file being right
(a window is advice; a planner refusal just leaves the code in T1). New code still goes through
live windows as usual.

Profile counters count through a per-process table, so the saved copy of a block that carries a
counter region has the region filled with `nop`s (the live code is not touched) and replays as
an ordinary uncounted block.

## 6. Faults

A T1 block's guest-memory accesses have recovery records (host instruction offset, resume
offset, guest PC) that turn a host fault into the precise guest fault. `rox aot` images did not
carry them, so a guest fault in an imported block was not recoverable. The translator's
persistent block form now carries them (`CachedBlock::fault_sites`; `rox aot` format version 4
stores them too) and a replay restores them; Go's nil checks depend on this.

## 7. Invalidation

* **Changed file**: another stat identity is another file name (main executable) or an image
  that is not live as recorded (library): nothing is replayed for it. The stale records are
  dropped by the next save of that program, the stale file by the size cap.
* **Changed code at the same identity** (should not happen): the word hash refuses the block.
* **Self-modifying and JIT code**: never written and never replayed (section 1). Replayed
  blocks are watched by the same `CodeGuard` as translated ones, and every run-time
  invalidation works on them.
* **Translator changes**: `CODEGEN_VERSION` and every switch are in the fingerprint; the file
  format has its own version in the key and in the header.

## 8. Concurrent writers and size

A save writes `<name>.tmp.<pid>.<n>` in the cache directory and renames it over the final
name; readers keep the file they mapped and later ones see the new one, never a torn one. Two
writers of one key (`make -j` running the same compiler) both win in turn: the last rename
stays, the other's additions are lost and translated again by a later process. No lock is
taken.

One file is at most 256 MiB (`ROX_CODE_CACHE_MAX_FILE`); a file whose layout has crept past
half the code cache (holes are never reused) is deleted and rebuilt. The directory is capped at
2 GiB (`ROX_CODE_CACHE_MAX`): a save that creates a file (and one save in 32 otherwise) lists
the directory and deletes the least recently used files down to 3/4 of the cap, plus temporary
files older than an hour. An open refreshes the file's mtime when it is more than a day old,
which is what "recently used" means.

## 9. Safety

The cache is executable content and is trusted exactly like the rox binary: the directory is
created `0700`, files `0600`, and a file that is not owned by the effective user or is group- or
world-writable is ignored. A file whose header or meta section fails validation is deleted and
rebuilt. A damaged index or record can only make lookups miss: every record is bounds-checked
and checksummed before use, and the translator checks the structure of what it is asked to
publish (inside the reserved layout, no overlap with a replayed block, sites and fault records
inside the block). Any failure means "translate as usual". Nothing is reported on stderr unless
`ROX_CODE_CACHE_VERBOSE=1`.

The cache is silently off under a debugger, with `rox aot`/`ROX_AOT_*`, with the T1 debug knobs
(`ROX_T1_BISECT`, `ROX_T1_REMAP`, single step), with an SVE or SME persona (blocks are
specialised on the vector length and the streaming mode, which a file does not record), with
the caller-flag experiments, and in interpreter runs. `--no-code-cache` and `ROX_CODE_CACHE=0`
turn it off explicitly.

## 10. Numbers and default

Measured on the implementing wave's tree (main v22994, `CODEGEN_VERSION` 39) on a shared host
whose load average moved between 5 and 20 during the runs, so wall times are the best of the
repeats and the CPU time of the whole process tree is given where it matters. "Cold" is a run
that starts from an empty cache directory and fills it; "warm" is any later run.

**The Go toolchain** (`rox --rootfs` on the compat matrix's Go 1.23 image, the `go-run` and
`go-build-run` commands; wall seconds / CPU seconds; qemu takes 23–25 s):

| | cache off | cold | warm |
|---|---|---|---|
| `go-run`, `--threads=parallel` | 24.1–26.3 / 71–74 | 17.1–18.7 / 47 | **15.5–16.9 / 38–40** |
| `go-run`, coop | 44.2–44.7 / 44 | 36.0 / 36 | **30.9–31.7 / 31** |
| `go-build-run`, `--threads=parallel` | 25.3–27.3 / 70–74 | 17.4–18.3 / 46–50 | **15.2–16.7 / 38–39** |
| `go-build-run`, coop | 45.9–47.7 / 44–46 | 45.5 / 40 | **31.5 / 31** |

Even the cold run wins, because a build runs the same two tools a hundred times and the
second process already finds the first one's file. Per process tree, a coop `go run`
translated 3.10 M blocks without the cache (40 s of translation by the dispatcher's own
clock) and 0.36 M with a warm one (4.9 s), replaying 3.2 M; the directory is 32–50 MiB (the
compiler's threaded-phase file reaches 30 MiB and 88 k blocks). In the warm coop profile the
cache's own work (index search, record checks, publishing) is about 6% of the samples and
translation 1–2%.

**The compat matrix** (`tools/compat/run.sh`, each case in a fresh overlay, so every case
starts cold; a build with the cache on by default; t2 / t2+parallel seconds):

| case | cache off | on (cold per case) |
|---|---|---|
| `go-run` | 41.4–51.5 / 23.7–24.8 | 35.5–41.5 / 17.3–19.6 |
| `go-build-run` | 41.4–51.9 / 25.1–27.0 | 35.2–39.5 / 18.5–22.1 |
| `py-venv` | 6.4–7.0 / 6.4–7.5 | 6.1–6.4 / 6.1–6.7 |
| `bash-fork-exec` | 1.19–1.25 / 1.23–1.27 | 1.16–1.23 / 1.17–1.23 |
| `gcc-hello` | 0.50 / 0.50–0.51 | 0.52–0.59 / 0.54–0.57 |
| `make-j2-multifile` | 1.74–1.84 / 1.74–1.87 | 1.94–2.0 / 1.91–1.98 |

All six pass on both engines either way, and the whole matrix run with the default-on build
passes 48/48 on t2 and on t2+parallel, like main. The last two are the cost of a cold cache on a job
that runs each tool once or a few times:
the save (encoding and writing `cc1`'s blocks) is paid and not yet earned back.

**Single process** (ms, best of 7–9; off / warm):

| | off | warm |
|---|---|---|
| `busybox true` | 3.6–3.7 | 2.6–2.7 |
| `busybox sh -c 'echo hi; ls /'` | 14.0–14.5 | 9.6 |
| zstd -16 | 64–67 | 45–48 |
| xz -6 | 298 | 280–285 |
| lua | 288 | 264 |
| sqlite (apps bench, t1 / t2) | 256 / 271 | 215 / 216 |
| busybox sh loop (regions) | 231–232 | 233 |
| glibc loop (one region) | 290–295 | 290 |

The apps bench geomean goes from 72.5% / 72.9% of native (t1 / t2) to 78.6% / 79.0% with a
warm cache, with the same regions as the cold runs (lua 3, xz 3, zstd 4, sh 6). With the cache
off the build is indistinguishable from main (`ab.sh 5`, t1 and t2 ms main/new: zstd 58/60 and
62/59, sh 251/252 and 232/233, lua 250/251 and 261/259, xz 249/260 and 266/252).

**Default.** The cache was opt-in for its first wave. It was never slower warm, and the first
run of a short compile job pays up to 15% once. What argued for waiting was not speed: code is
executed from files that outlive the process, so a bug in the replay path would persist across
runs and look like a guest bug, and it writes up to 2 GiB under `~/.cache` without being asked.

**Flipped 2026-11-28** after a one-hour soak of a `ROX_CODE_CACHE_DEFAULT=1` build on main
v23212 (tools/soak/soak.sh, every phase, both thread modes): quiet coop 1134/1134, quiet
parallel 1944/1944, stress parallel 7664/7664, stress coop 4271/4280 (the nine are coop
java-hello at its 80 s limit, as without the cache). Under stress, go-build-run p50 went
34.5 → 25.1 s and go-run 33.2 → 24.3 s against the cache-off soak. The compat cases each run in
a fresh chroot, so they exercised sharing between the processes of one job; the guest phase
(many concurrent jobs on one 3.8 MB directory) and tests/transparent_cache.rs exercised reuse
across runs.

* `ROX_CODE_CACHE=0` and `--no-code-cache` turn it off; `ROX_CODE_CACHE_MAX` sets the cap
  (default 2g); `ROX_CODE_CACHE_DIR` moves it.
* `rox cache` prints the state, directory and size; `rox cache clear` deletes the files;
  `rox doctor` reports the directory and whether it is writable.
* A binary built with `ROX_CODE_CACHE_DEFAULT=0` in its build environment has it off by default.
* No usable directory (no `HOME`, a relative path) or a read-only one: runs start cold, as
  before.

## 11. What is left

* **Fork children start from the file, not from the parent's code.** A fork child gives up the
  parent's code cache (a shared mapping) and replays its blocks from disk on demand. Keeping
  the parent's translations (a private copy of the mapping) would make a fork free and needs no
  file; it is a change in the process layer, not here.
* **Cold cost.** The save runs in the exiting process. Writing it from a detached child, or
  appending to the file instead of rewriting it, would remove the cold-run cost on short jobs.
* **SVE/SME personas** are not cached (blocks are specialised on the vector length).
* **Unmapped images.** The image tracker never forgets an image, so code that a guest JIT
  writes over a `dlclose`d library's addresses is attributed to that library. Such a block is
  only replayed when its page is not writable and its words hash to the recorded value, so this
  costs nothing today, but the tracker should follow `munmap`.
* **Lost updates.** Two processes that extend the same file at once keep one extension. A
  merge at save time is possible only for blocks of the common ancestor's layout.
* **Regions.** A recorded window is replayed whole at the first visit of one of its heads
  (25 ms for the Go compiler's). Caching the region code itself needs the format to carry
  region ranges and the callees a region embeds.
