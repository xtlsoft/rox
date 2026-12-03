# rox-aot — persistent T1 code cache

`rox-aot` serializes the translated code of a running T1 (template JIT) code cache and loads it
back into a fresh cache at the same base, so a steady run of a static `ET_EXEC` **or a static
PIE** does no translation. The crate owns the versioned file format, integrity validation, the
guest-identity and guest-word checks, and the save/load driver. T1 owns the code generation and
the minimal `cache_image`/`import_cache` API; see the crate documentation (`src/lib.rs`) for the
exact byte layout.

## Using it

Train a cache from a fixture (guest output and exit status are unchanged):

```sh
cargo run -p rox-cli -- aot target/guests/arith        # writes target/guests/arith.roxaot
# or, explicitly:
ROX_JIT=1 ROX_AOT_DUMP=/tmp/arith.roxaot ./target/debug/rox run target/guests/arith
```

Run with the cache. Hits execute imported code; any miss translates normally:

```sh
ROX_JIT=1 ROX_AOT_CACHE=/tmp/arith.roxaot ./target/debug/rox run target/guests/arith
```

`ROX_JIT_VERBOSE=1` prints `JitStats { translated, aot_loaded, invalidated_blocks, invalidations,
aot_filtered, ... }`; a fully cached run has `translated: 0`. `ROX_AOT_TRACE=1` logs every
dispatcher translation, which is how a miss is attributed to a guest PC.

## Guarantees and limits

* The image is position-fixed: it records the cache executable base and requires a fresh cache
  at the same base and capacity, because chains, paired calls and dispatch entries are relative
  displacements between recorded block offsets. Blocks need not be contiguous: a cache exported
  after an invalidation has holes, and the importer replays them so the survivors keep their
  offsets.
* **One image at one bias.** The header records a `GuestIdentity`: the ELF fingerprint, the load
  bias the loader chose, the relocated entry point and the image's mapped span. A cache is only
  used when all four match the run. Blocks are keyed by absolute guest PC and the generated code
  embeds absolute guest PCs, so a different bias is a *hard* fallback rather than a miss: the
  recorded PCs would name other bytes. `ROX_PIE_BASE` names the bias a cache is expected to
  have; setting it to a base the loader did not use disables the cache instead of executing code
  trained for other addresses.
* **Code identity per block.** Every block records the FNV-1a hash of the guest instruction words
  it was translated from, and every block is compared with live memory before an import. A block
  whose words changed — self-modifying code, a JIT page, a changed shared library, a page that is
  not mapped yet — is dropped with its dispatch entry and the survivor layout keeps its holes.
* The header also records the format version, architecture, T1 configuration fingerprint, persona
  fingerprint and a roster hash over the payload (blocks, code, chain sites and dispatch). Magic,
  version, architecture, base, capacity, config, persona, guest identity and each block's words
  are checked before import; corrupt or stale files are rejected and the caller translates from
  scratch.
* The roster hash is an integrity check, not a signature. A cache file contains executable code:
  load only files produced by a trusted rox build from a trusted guest.
* **Invalidation while cached.** A cached run can rewrite its own code: `IC IVAU` drops the
  blocks overlapping the line, `IC IALLU` drops everything, and a guest store into a writable
  code page is detected word for word on the T0 fallback path. A dump after such a run exports
  only the live blocks. The full contract, including the one case rox does not trap (stores
  executed by T1 code, which the architecture requires the guest to flush anyway), is in
  [`docs/aot-cache.md`](../../docs/aot-cache.md).
* Known gaps: a store executed by T1-generated code into a writable code page is not trapped until
  the guest's `IC IVAU`/`IC IALLU`; the image only covers blocks the training run executed, so a
  different call graph produces misses (translation on demand); a post-invalidation dump keeps the
  dead bytes as holes, so the file is larger than the live code.

## Measured cost

`cargo xtask aot-bench` trains a cache per fixture and times whole processes (startup, load,
run, teardown), median of 11 runs, on the development host:

| fixture    | T0 ms  | T1 ms  | cached ms | T1 → cached | cache KiB |
|------------|--------|--------|-----------|-------------|-----------|
| arith      | 3.62   | 1.31   | 1.27     | 1.03x       | 4         |
| coremark   | 178.59 | 7.52   | 5.48     | 1.37x       | 123       |
| coremark100| 880.07 | 21.34  | 19.29    | 1.11x       | 123       |
| pie_hello  | 6.49   | 11.03  | 4.67     | 2.36x       | 242       |
| pie_work   | 6.73   | 12.55  | 5.14     | 2.44x       | 268       |

Static PIE gains the most: loading and relocating a glibc PIE costs more than running the tiny
program, and T1's translation (about 765 blocks for pie_hello) is what the cache removes. PIE
fixtures recorded `bias 0x10000` and 0 warm-start translations.
