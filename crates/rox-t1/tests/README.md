# rox-t1 tests and benchmarks

## Running the suite

```
cargo test -p rox-t1
```

The suite is a differential harness: every case runs the same guest program on T0
(`rox-interp`, the reference interpreter) and on T1, then compares x0..x30, SP, PC, NZCV and
the complete guest memory image. A T1-only result is never accepted as "correct"; T0 is the
oracle.

| file | what it covers |
|------|----------------|
| `differential.rs` | integer, logical, move-wide, conditional select and branch families |
| `control.rs` | BL/RET, BR/BLR, SVC, block limits, backward branches, mid-block entries |
| `flags.rs` | NZCV polarity per producer, flags at block entry, flag liveness and the kill switch |
| `pack_masks.rs` | the per-bit live-mask pack: the condition/bit matrix, partial packs from one producer on two arms, a partial tuple never reaching a boundary, `CSEL`/`CCMP` consumers needing all four bits, the chained/unchained and value-cache combinations, and both kill switches |
| `caller_flags.rs` | caller sets and return liveness: live, dead and mixed callers, a late call site, a `BLR` target, recursion, modified `x30`/`ret x9`, the kill switch and the counter deltas |
| `call_site_flags.rs` | the per-call-site liveness byte: live, dead and inherit continuations, a pass-through region behind a dead site, mixed callers of one callee, recursion, a tail call, a `BLR`, an unpaired `RET`, a modified `x30`, the kill switches, the global-bit/per-site interaction and the persistent cache fingerprint |
| `memory.rs` | widths, sign extension, pre/post index, pairs, unaligned accesses |
| `coverage.rs` | bitfield matrix, MADD/MSUB, ADD/SUB extended, ADR/ADRP, register-offset and literal addressing, CCMP/CCMN |
| `fold.rs` | the memory-operand folds and their conservative fallbacks |
| `chain.rs` | patched exits (both compile orders), self loops, chained calls, host-stack safety, the unpatch back to the cold half (pooled and inline) |
| `call_pairing.rs` | host BL/RET pairing, nested and mutual recursion, modified x30, syscall unwinding, the kill switch |
| `indirect.rs` | shadow-map dispatch: BLR/BR/RET xN hits, miss-then-hit, hash collisions, self-recursive indirect calls, syscall exits through a hit, cache rebinding, `reset_chains`, the kill switch |
| `misc.rs` | refusal semantics, cache reuse, configuration validation, block metadata, the shared home, shared exit-stub and cold-stub pool layouts |
| `coremark.rs` | the whole CoreMark guest on T1 and T0: final register file, PC, NZCV, the complete guest image and the captured output must match; also the code-density profiler below |
| `persist.rs` | the persistent image at the `T1` API: replay without translation, holes after an invalidation, dispatch re-publication, base/capacity checks, reserved-layout replay in two steps, the configuration fingerprint, and the regenerated cold-stub pool |
| `decode_cache.rs` | the per-PC decoded-block cache: a repeated compile hits it, `reset_chains` and a cache rebinding clear it, the kill switch translates the same code, translator instances do not share entries, and a rewritten guest word is only visible after reset |
| `value_cache.rs` | the block-local value cache, run with the switch on *and* off: a load/use/store chain, a paired call, a syscall exit, an indirect exit, flags materialisation on both arms of a conditional branch, aliasing base/destination, a loop body, static homes never cached, and the counters the switch moves |
| `sha256_rounds.rs` | an in-place rotate (`ror w24, w24, #6`) whose value-cache slot must be loaded before the rotate, and liblzma's 64-instruction SHA-256 round block |
| `link_home.rs` | the link register's home (`x30` in `rsi`, free since the call frame is reached through `CpuState::jit_frame`): nested calls that save and restore x30, recursion deeper than the paired-call limit, `BLR`, returns to a computed link, `BR x30`, x30 as an ordinary operand (base with writeback, pair half, shift count, select source, loop accumulator) and a wide self-loop that borrows the link home with and without a side exit; each under the default map, x30 in memory, another register in `rsi`, the memory-only map, no loop homes, no value cache and unchained |
| `loop_registers.rs` | loop-local and block-local homes (`T1Config::loop_registers`, on and off): a self-loop with unmapped accumulators, a loop that needs a flag save while `r10` is a loop home, a straight-line block ending in a paired call and return; the `lea` form of ADD/SUB between a compare and its reader; CCMP/CCMN for every NZCV immediate; the stack flag save and the entry restore that replaced `pushfq`/`popfq`; `abi_return_flags`; superblock side exits (`T1Config::superblocks`) with flags in every state and a two-block loop merged into a self-loop |
| `move_shapes.rs` | the move selector and the in-place ALU shape: every `ORR`/`ADD`/`SUB`/`AND`/`BIC`/`ORN`/`EON` alias with an `XZR` operand, X and W forms (a W write clears the upper half), `ORR` shifts, SP operands, flags live across a move, the in-place 32- and 64-bit paths, and the chained, paired, unchained, memory-only-map and value-cache configurations |
| `bitfield.rs` | the complete SBFM/UBFM/BFM matrix (all 64x64 X and 32x32 W immr x imms pairs, out-of-place and in place), XZR operands, a flags-live variant, and the kill switch |
| `addressing.rs` | register offsets for every extend/scale option, every width and sign, unscaled and pre/post immediates, pair forms, SP bases, and the base-aliasing cases |
| `compare.rs` | CMP and CMN with home / CpuState / XZR operands, both widths, all three shift kinds and six amounts, with the complete NZCV word checked through conditional selects |

The configuration switches keep every optimisation honest and are exercised by the tests:

* `T1Config::chain = false` runs one block per `run_block` call and keeps exits unpatched.
* `T1Config::flag_liveness = false` materialises NZCV at every strict exit (the pre-liveness
  convention). `T1::stats()` reports how many materialisations and restores each translation
  emitted, so the difference is observable.
* `T1Config::direct_conditions = false` restores the pre-change conditional-exit code: a block
  whose only flag read is its terminating `B.cond` unpacks NZCV into EFLAGS and packs it back at
  its exits, `CBZ`/`CBNZ` compare a home register against an immediate and spend a scratch
  register on XZR, and `TBZ`/`TBNZ` use the mask-and-shift bit extraction instead of `bt`.
  `T1::stats().direct_entries` and `.direct_conditions` count the direct form (both zero with
  the switch off); `direct_flags.rs` runs every program both ways and `coremark.rs` has an
  interleaved A/B (`bench_direct_conditions_ab`).
* `T1Config::pack_masks = false` restores the boolean flag analysis and the ten-instruction
  four-bit pack at every site, byte for byte. With it on, the analysis answers a *mask* of the
  bits the successor reads before writing them and the exit packs exactly those, zeroing the
  rest: `EQ`/`NE` need `Z`, `CS`/`CC` need `C`, `MI`/`PL` need `N`, `VS`/`VC` need `V`,
  `HI`/`LS` need `C`+`Z`, `GE`/`LT` need `N`+`V` and `GT`/`LE` need `Z`+`N`+`V`. A pack of
  one bit is four host instructions instead of ten. `T1::stats()` reports `.partial_packs`
  and the `.pack_masks` histogram, so a test can assert the exact mask a site chose;
  `pack_masks.rs` runs the whole condition matrix with it on and off. The switch is
  independent of chaining, pairing, indirect dispatch and the value cache.
* `T1Config::caller_flags = true` enables caller-continuation return liveness (off by default;
  see the section below). A `RET x30` follows the `pc + 4` continuations of its known `BL` call
  sites instead of always materialising NZCV; the optimistic pack is conditional on a monotone
  caller-liveness bit in the call frame. `T1::stats().caller_flags_sites` counts the conditional
  sites, `.caller_flags_bumps` the bit transitions (the points a static policy would have had to
  recompile for), and `.caller_flags_recompiles` is zero by construction. `caller_flags.rs` runs
  every shape with the switch on and off; `coremark.rs` has `bench_caller_flags_ab`.
* `T1Config::call_site_flags = true` enables the per-call-site liveness byte (off by default;
  see the section below). A paired `BL` installs the kind of its own `pc + 4` continuation
  (`live`, `inherit` or `dead`) in the call frame and saves the caller's byte; a `RET x30`
  that validated its link restores it and gates its own pack on the installed one. `Inherit`
  is a copy of the caller's byte and `Dead` is a zero store, so deadness propagates down a
  whole call chain; a `BLR`, a dispatcher entry, a mismatched link and the depth-limit slow
  path force the byte back to one. `T1::stats()` reports `.call_site_flags_sites`, the
  `.call_site_flags_live` / `_inherit` / `_dead` split and `.ctx_gate_sites`, the exits whose
  pack became conditional. `call_site_flags.rs` runs every shape both ways against T0;
  `coremark.rs` has `bench_call_site_flags_ab`. The call frame grew two fields, so
  `CODEGEN_VERSION` was bumped for the frame growth (it is 5 now) and the persistent-cache
  fingerprint changes with the switch.
* `T1Config::call_pairing = false` disables host BL/RET pairing and restores the
  dispatcher round trip for every call and return. `T1::stats()` reports the paired call and
  return sites; the differential tests run the same programs with pairing on and off. Pairing
  additionally requires `chain = true`, so `check_unchained` behaviour is unchanged.
* `T1Config::template_shapes = false` restores the generic zero/or/store templates for the
  move aliases, the unshifted in-place ALU fold and the per-block home masks, i.e. the code
  before the template-shape work. `move_shapes.rs` runs every shape with it on and off;
  `ROX_T1_NO_TEMPLATE_SHAPES=1` sets it in the CoreMark profile, and the generated code is then
  the pre-change code instruction for instruction.
* `T1Config::value_cache = true` enables the block-local value cache (off by default, see the
  section below). `T1::stats().value_promotions` and `.value_flushes` report what it did;
  `value_cache.rs` runs every program with the switch on and off and compares both against T0.
* `T1Config::indirect_dispatch = false` removes the shadow-map probe from `BR`/`BLR`/indirect
  `RET` and restores the plain "write pc, return" exit. `T1::stats().indirect_sites` is then
  zero, `T1::indirect_stats()` reports zero hits and misses, and `T1::dispatch_entries()` is
  zero; `indirect.rs` runs the same programs both ways. It also requires `chain = true`, for
  the same reason pairing does.
* `T1Config::cache_flag_liveness = false` drops the cross-block live-in memo on every new summary
  again, i.e. re-walks each successor for every query. `T1::stats().flag_queries` and
  `.flag_query_nodes` count the queries and the summaries they visit; `flags.rs` runs a diamond
  both ways and `coremark.rs` has `bench_flag_liveness_ab`.
* `T1Config::compact_exits = false` restores the pre-change cold exit (`movabs` + store + a zero
  immediate); `misc.rs` checks both forms against T0 and that the compact one is smaller.
* `T1Config::precompute_home_sequences = false` encodes the root prologue and shared epilogue per
  block again; `misc.rs` checks that the generated bytes are identical.
* `T1Config::shared_home_sequences = false` restores the per-block prologue and epilogue. With
  chaining on (the default), every block moves the same homes, so the default emits one
  out-of-line prologue and epilogue at the start of the code cache: a root entry is a five-byte
  `call`, the prologue pops the body entry into `r11`, saves the callee-saved homes, loads every
  guest home and `push`/`ret`s to the body (keeping the return-address stack balanced), and every
  exit jumps to the shared epilogue. On the CoreMark corpus that is 99,539 -> 48,936 code bytes
  (-50.8%) with the same generated body templates; `misc.rs` checks the two layouts and
  `coremark.rs` asserts the density gate. `ROX_T1_NO_SHARED_HOMES=1` sets it in the CoreMark
  profile, and `bench_shared_home_ab` is the interleaved A/B.
* `T1Config::shared_exit_stubs = false` restores the per-exit cold halves. With chaining on, a
  direct exit is a five-byte chain `jmp` plus its cold fall-through; the default emits that
  fall-through once for the whole cache (in the same offset-zero blob as the home sequences) and
  each site becomes `mov ecx, imm32` (the guest PC; `mov rcx, imm64` above 4 GiB) plus a
  five-byte `jmp` to it. An indirect exit becomes one five-byte `jmp` to one shared copy of the
  shadow-map probe and its dispatcher fallback. On the CoreMark corpus the exit paths are
  27,390 -> 17,947 bytes and the cold stubs 13,872 -> 7,744, taking the corpus from 48,936 to
  39,493 bytes; `misc.rs` pins both layouts, the differential equivalence and the unchained
  fallback, and `bench_shared_exit_stubs_ab` is the interleaved A/B.
  `ROX_T1_NO_SHARED_EXIT_STUBS=1` sets it in the CoreMark profile.
* `T1Config::stub_pool = true` pools a direct exit's cold half by guest PC instead of by exit
  site. One entry per distinct exit PC lives in the tail of the code cache (`mov ecx, imm32`
  plus a five-byte `jmp` to the shared stub) and every site becomes the five-byte jump alone;
  chaining rewrites the same displacement, and an unpatch points it back at the entry. The pool
  is not part of a persistent image (the importer rebuilds it from the recorded chain sites),
  so the switch is part of the configuration fingerprint and `CODEGEN_VERSION` is 5.
  **Off by default**: it saves 4.8% of the translated bytes and 18.1% of the block code but
  costs about 5% of translation and 0.8-2.7% of the wall, because the entries are per-new-PC
  work and the shorter sites move the chain-site alignment nops; see the measurement section
  below. `misc.rs` pins the three forms (pooled/shared/inline) and the per-PC sharing,
  `chain.rs` the unpatch, `persist.rs` the regenerated pool and its AOT key, and
  `bench_stub_pool_ab` is the interleaved A/B (`ROX_T1_STUB_POOL=1` turns it on for a
  profile or a density run).
* `T1Config::split_at_unsupported = false` refuses a whole block that contains an instruction
  without a template instead of translating the prefix; `misc.rs` checks both behaviours.

`indirect.rs` drives its own compile-on-demand dispatcher instead of the shared runner, so it
can observe the counters per site: a lookup in the block map (not a re-translation), then
`run_block`. That is what makes "the target was already published, so the probe hits" testable,
and it is also why the collision test can pick two PCs exactly `4 * TABLE_ENTRIES` bytes apart
(the index hashes `pc >> 2`, so that distance always collides).

## Profiling the generated code

`coremark.rs` is also the code-density profiler. The guest fixture must exist
(`cargo xtask coremark` builds `target/guests/coremark`); the test skips without it. It loads
the static ELF itself into a `rox_mem::HostSpace` (the identity mapping generated code needs),
emulates the three syscalls the port makes (`write`, `clock_gettime` with a deterministic
clock, `exit`) and runs the guest on both tiers. With these environment variables it prints
what the template work needs:

* `ROX_T1_PROFILE=1` enables `T1::enable_profile` and prints, per translated block, its guest
  PC, host entry, body offset, host bytes and one `InstSpan` per guest instruction (guest PC,
  host address, byte range, operation name), plus `T1Stats` and the time spent translating.
  Each block also prints `flag need <pc> <mask>` and one `flag exit <pc> <successor> <mask>`
  per direct exit, which is the pack profile; joined with the `edge` counts it attributes
  every executed pack to its successor and to the bits it had to write.
* `ROX_T1_COUNT=1` reruns T1 with chaining, call pairing and indirect dispatch off, so every
  guest block goes through the dispatcher once and the per-block execution counts are visible
  (`exec <pc> <count>`). Template bodies are unchanged; only the exit sequences differ.
* `ROX_T1_DUMP=1` writes the generated code region to `target/t1-coremark.bin`; disassemble it
  with `objdump -D -b binary -m i386:x86-64 --adjust-vma=0x80400000` (the RX view of the
  4 MiB `Cache::new` used by the test).
* `ROX_T1_NO_DECODE_CACHE=1` runs the same guest with `T1Config::decode_cache = false`, the
  kill switch, for an A/B of translation time. The profile prints the decode-cache counters
  alongside `T1Stats`.
* `ROX_T1_NO_TEMPLATE_SHAPES=1` runs the same guest with `T1Config::template_shapes` off, the
  kill switch for the move selector, the in-place ALU fold and the per-block home masks: the
  generic templates come back and the generated code is the pre-change code instruction for
  instruction (the CoreMark count-mode profile matches it exactly: 74,782 code bytes, 9,217
  static and 29,027,704 dynamic body instructions).
* `ROX_T1_EDGES=1` (with `ROX_T1_COUNT=1`, where every block returns to the dispatcher) also
  prints `edge <from> <to> <count>` for every guest block transition, which is what attributes a
  conditional branch's two arms to their successor PCs.
* The translation kill switches can be flipped per run for an A/B: `ROX_T1_NO_CACHE_FLAG_LIVENESS=1`,
  `ROX_T1_NO_COMPACT_EXITS=1`, `ROX_T1_NO_PRECOMPUTE_HOMES=1`,
  `ROX_T1_NO_SPLIT_UNSUPPORTED=1`, `ROX_T1_NO_PACK_MASKS=1`, `ROX_T1_NO_SHARED_HOMES=1` and
  `ROX_T1_NO_SHARED_EXIT_STUBS=1`. The
  matching interleaved benchmarks in `coremark.rs` are `bench_flag_liveness_ab`,
  `bench_compact_exits_ab`, `bench_precompute_homes_ab`, `bench_split_unsupported_ab`,
  `bench_pack_masks_ab`, `bench_shared_home_ab` and `bench_shared_exit_stubs_ab`;
  `bench_translate_once` is the single-run
  entry point for a `callgrind --toggle-collect='*T1::compile*'` profile of the real translation
  path.
* `ROX_T1_CALL_SITE_FLAGS=1` runs the same guest with `T1Config::call_site_flags` enabled (it
  is off by default), so the differential CoreMark run covers the per-site byte, and
  `ROX_T1_NO_CALL_SITE_FLAGS=1` is the kill switch for the A/B (the generated code is then the
  pre-change code byte for byte: 48,936 bytes for the chained CoreMark corpus under the shared
  home sequences, 99,539 with `ROX_T1_NO_SHARED_HOMES=1`; 39,493 with the shared exit stubs,
  48,936 with `ROX_T1_NO_SHARED_EXIT_STUBS=1`).
* `ROX_T1_CALLER_FLAGS=1` runs the same guest with `T1Config::caller_flags` enabled, so the
  differential CoreMark run (state, full memory image, output and CRCs) covers the caller
  continuation path as well as the A/B benchmark.
* `ROX_T1_VALUE_CACHE=1` runs the same guest with `T1Config::value_cache` enabled, so the
  profile's `value_promotions` / `value_flushes` counters and the code dump can be compared with
  the default run. `cargo test -p rox-t1 --test coremark -- --ignored --nocapture
  bench_value_cache_ab` does the full interleaved A/B (add
  `ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark400` for the steady-state guest).

Joining the three (execution count per block x instruction count per `InstSpan`) gives host
instructions per guest template; `T1Stats::code_bytes` and `T1Stats::blocks` give code size
without the profiler. For a whole-process instruction count, `valgrind --tool=callgrind` on
`ROX_JIT=1 target/debug/rox run target/guests/coremark` works too, but note that the flag work
it counts is cheap only in wall-clock terms: removing two `pushfq`/`popfq` round trips per
taken branch cut wall time by 2x for a 6% instruction-count change, so wall time is the metric
to trust.

### Code density: the shared home sequences

With chaining on, every block's root prologue and shared epilogue moved the same eight homes,
so ~460 identical 50-byte prologues and 65-byte epilogues were emitted inline. The default now
writes them once at cache offset zero and gives each block a five-byte root `call`; the
prologue pops the body entry into `r11`, does the saves and loads, pushes the body entry back
and `ret`s to it, so the return-address stack stays balanced and the saved homes sit below the
Rust return address exactly as before. Every exit jumps to the shared epilogue.

The CoreMark profile (`ROX_T1_PROFILE=1 ROX_T1_DUMP=1`, 20-iteration gate) now reports:

| region | bytes | share |
|--------|-------|-------|
| shared blob at offset 0 (prologue, epilogue, two exit stubs) | 208 | 0.5% |
| 460 five-byte root calls | 2,300 | 5.3% |
| guest-instruction templates | 19,246 | 44.5% |
| exit paths | 17,947 | 41.5% |
| 16-byte alignment gaps between blocks | 3,534 | 8.2% |
| **total cache footprint (dump)** | **43,235** | |
| **`T1Stats::code_bytes` (block bytes only)** | **39,493** | |

The exit paths break down as 7,744 bytes of cold stubs (10 bytes per direct exit: `mov ecx,
imm32` plus a `jmp` to the shared stub), 3,232 of flag packs, 3,830 of chain `jmp`s, 1,096
of chain-site alignment nops and the rest the per-arm `jcc`s and the indirect exits' five-byte
`jmp`s. `T1Stats` reports those categories per run (`.prologue_bytes`, `.exit_bytes`,
`.flag_bytes`, `.stub_bytes`, `.align_bytes`, `.epilogue_bytes`) and
`BlockProfile::template_bytes` is the block minus them, so a change is attributable without
disassembling the dump.

The corpus went 99,539 -> 48,936 -> 39,493 bytes of block code; the fresh `coremark400` AOT
image follows. The next density levers are the flag packs (sharing one costs two host
instructions per pack on the ~213k dynamic packs the 20-iteration guest takes, which is a
measurable loss) and the 16-byte block alignment (3.5 kB of the footprint above, worth a
speed check before changing).

Interleaved A/B (`bench_shared_home_ab`, 31 rounds, `ROX_T1_BENCH_BASE` pinned) against
`shared_home_sequences = false` (measured when the shared exit stubs were not yet in):

| guest | on (ms) | off (ms) | wall delta | translate delta | code delta |
|-------|---------|----------|------------|-----------------|------------|
| coremark (20) | 2.50 | 2.55 | -0.85% | ~0% | -50.8% |
| coremark100 | 6.84 | 6.82 | +0.21% | ~0% | -50.8% |
| coremark400 | 23.45 | 23.33 | +0.58% | -3.9% | -50.8% |

The gate is a small win (translation and smaller code dominate), steady state is within a
layout-sensitive ~0.5% of the inline layout, and translation is consistently a few percent
faster. Switching the epilogue only (per-block prologue) measured +0.5% at 400, so the small
steady-state delta tracks where the epilogue bytes live rather than the prologue handshake;
the CLI numbers below show the overall effect is neutral-to-positive.

### Code density: the shared exit stubs

Every direct exit is a hot five-byte chain `jmp` plus, inline, the 18-byte cold half that
writes `CpuState::pc`, returns `NextPc` and jumps to the shared epilogue; an indirect exit
carried its whole ~43-byte shadow-map probe inline. Both are dead or duplicated bytes: a
patched site never runs its cold half, and the probe is byte-identical at every site (the
target is always in `r11`). The blob at cache offset zero therefore also holds one cold
direct-exit stub (`mov [state+pc], rcx`, `xor eax, eax`, `jmp epilogue`), one indirect-exit
stub (probe plus dispatcher fallback) and the site becomes `mov ecx, imm32` + `jmp` (ten
bytes; 15 for a guest PC above 4 GiB, which needs `mov rcx, imm64`) or one five-byte `jmp`.

Interleaved A/B (`bench_shared_exit_stubs_ab`, 31 rounds, `ROX_T1_BENCH_BASE` pinned) against
`shared_exit_stubs = false`:

| guest | on (ms) | off (ms) | wall delta | translate delta |
|-------|---------|----------|------------|-----------------|
| coremark (20) | 2.474 | 2.528 | -2.13% | -4.69% |
| coremark100 | 6.940 | 6.925 | +0.22% | -1.29% |
| coremark400 | 23.261 | 23.339 | -0.33% | -4.83% |

The exit paths lose 9,443 bytes and the cold stubs 6,128, the same blocks run, and the hot
site is untouched, so the win is the size and the translation time it saves (766 fewer 18-byte
sequences and 39 fewer probes to encode). The 100-iteration guest sits inside the layout noise,
as it did for the shared home sequences. `coremark400`'s AOT image went from 90,834 to 81,385
file bytes (39,493 code bytes), and replaying it is 24.64 ms against 24.96 ms translated
(median of 11 fresh CLI runs).

CLI, `ROX_JIT=1`, 15 interleaved rounds each, same guest fixtures:

| guest | HEAD median | with shared stubs | qemu-aarch64 8.2.2 |
|-------|-------------|-------------------|--------------------|
| coremark (20) | 4.157 ms | 4.105 ms | 5.973 ms |
| coremark100 | 8.759 ms | 8.832 ms | 12.438 ms |
| coremark400 | 25.524 ms | 25.104 ms | 35.560 ms |

That is 1.45x / 1.42x / 1.42x qemu including process startup, and neutral-to-better against
the previous head of the branch.

### Code density: the per-PC cold-stub pool (opt-in)

The shared cold stub still needed one `mov ecx, imm32` at every site, and the guest PC is
the only operand: 766 sites named 528 distinct PCs on the CoreMark corpus, because a join
point or a loop header is reached from several blocks. `T1Config::stub_pool` (off by
default) moves that materialisation into one **pool entry per guest PC**, parked in the tail
of the code cache: an entry is `mov ecx, imm32` (the PC) plus a five-byte `jmp` to the
shared stub, and the site becomes just its five-byte jump. The site's chain displacement
starts out on the entry, an unpatch points it back there (not at a zero fall-through), and
`import_cache` regenerates the entries from the chain sites a persistent image records, so the
pool needs no format field and no `CODEGEN_VERSION` field beyond the bump (5) that keeps an
old image from being replayed into the new form.

Measured on the CoreMark corpus: 766 sites, 528 entries, the per-site cold code drops from
7,744 to 84 bytes and the entries add 5,280, so the translated bytes go 39,493 -> 32,323
block + 5,280 pool = 37,603 (-4.8%) and the cache footprint 43,235 -> 40,803 (-5.6%). The
block code alone drops 18.1% (`ROX_T1_STUB_POOL=1 ROX_T1_PROFILE=1`).

Interleaved A/B (`bench_stub_pool_ab`, 31 rounds, `ROX_T1_BENCH_BASE` pinned), median of
three independent repetitions, against the default (`stub_pool = false`):

| guest | on (ms) | off (ms) | wall delta | translate delta |
|-------|---------|----------|------------|-----------------|
| coremark (20) | 2.46 | 2.40 | +2.66% | +4.83% |
| coremark100 | 6.76 | 6.65 | +2.11% | +4.80% |
| coremark400 | 22.64 | 22.37 | +0.82% | +5.28% |

(Each delta is the median of the three paired per-rep deltas; the ms columns are the medians
of the same runs.)

The same comparison in the CLI (two builds, 15 interleaved rounds, `ROX_JIT=1`) is inside
the host noise of this session: -0.76% at 20 iterations, +2.80% at 100 and -0.40% at 400, at
5.64 / 9.82 / 25.77 ms against qemu-aarch64 8.2.2's 6.32 / 11.78 / 34.72 ms (1.12x / 1.20x /
1.35x; the absolute numbers are inflated against the table above by a loaded host, so only
the within-session deltas are comparable).

So the code-size win is real (-4.8% of the translated bytes, -18% of the block code) and the
hot path is unchanged, but it is **not a wall-clock win**: the entries cost about 0.05 ms of
translation (one cache write plus one hash insert per new PC, measured at ~420 cycles per
entry before the table was made cache-friendly, ~70 after) and the shorter sites change the
chain-site alignment, which adds ~490 nop bytes that the hot exits execute. The switch is
therefore off by default, kept as an opt-in knob (and as the kill switch the layout, chain
and AOT tests run both ways); `T1Stats::pool_entries`, `.pool_sites`, `.pool_reuses` and
`.pool_bytes` report what it did, and `T1::pool_entries`/`pool_bytes` read the live map.

The next levers, in order: the flag packs (3,232 bytes; sharing one costs a `call`/`ret` on
every dynamic pack, and the 20-iteration guest takes on the order of 2e5 of them, so it needs a
measured A/B before it is worth anything), the 16-byte block alignment (3,534 bytes of the
footprint, 8.2%, with no measurable CLI difference at 8), and the chain-site alignment nops
(1,096 bytes, now the second-largest exit item and the reason the pool's hot exits got slower:
aligning the displacement field without padding it needs a different patch primitive).

## Benchmark note

Host: Intel Core Ultra 7 265K (Arrow Lake), Ubuntu WSL, rustc 1.90, `dev` profile (opt-level 2
with debuginfo). Guest: `target/guests/coremark` (aarch64, 20 iterations, static, built with
`-O2`). Command:

```
cargo build -p rox-cli
python3 - <<'EOF'
import subprocess, time, os, statistics
def run(env_extra):
    env = dict(os.environ); env.update(env_extra)
    times = []
    for _ in range(9):
        t = time.perf_counter()
        subprocess.run(["target/debug/rox", "run", "target/guests/coremark"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, check=True)
        times.append((time.perf_counter() - t) * 1000)
    return min(times), statistics.median(times)
print("T0", run({}))
print("T1", run({"ROX_JIT": "1"}))
EOF
```

The guest's CRCs must match qemu-aarch64 (`Total ticks` is clock-dependent and is the only
line that differs); T1 and T0 produce identical output.

Progression over this work (median of 9 runs; `ROX_JIT_VERBOSE=1` stats):

| state | T1 ms | T0 ms | speedup | executed block calls | t0 fallback steps |
|-------|-------|-------|---------|----------------------|-------------------|
| before chaining | 690 | 161 | 0.23x (slower) | 1,371,929 | 1,828,548 |
| block chaining + refused-PC cache | 94.9 | 161.2 | 1.70x | 367,911 | 1,828,531 |
| + flag liveness, flag-free branches, operand folds | 94.9 | 161.2 | 1.70x | 367,911 | 1,828,531 |
| + bitfield/MADD/extended/ADRP coverage | 49.2 | 161.3 | 3.28x | 237,384 | 732,497 |
| + register-offset/literal addressing, CCMP/CCMN | 14.7 | 159.0 | 10.82x | 43,523 | 1,538 |
| final re-measurement after the test/docs pass | 13.9 | 159.5 | 11.50x | 43,523 | 1,538 |
| before call pairing, kill switch off (same binary) | 14.5 | 154.6 | 10.7x | 43,523 | 1,538 |
| + direct BL/RET host pairing | 14.1 | 154.6 | 11.0x | 13,795 | 1,538 |
| before shadow-map dispatch, kill switch off (same binary) | 14.36 | 155.8 | 10.9x | 13,795 | 1,538 |
| + shadow-map indirect dispatch | 14.37 | 153.9 | 10.7x | 545 | 1,538 |
| before static register map, kill switch on (same binary) | 15.20 | 153.9 | 10.1x | 545 | 1,538 |
| + static map: x0..x4 and SP in callee-saved homes | 14.40 | 156.3 | 10.86x | 545 | 1,538 |
| before the flag pass-through, measured again | 13.86 | 155.6 | 11.23x | 545 | 1,538 |
| + flags: neutral blocks and loop cycles skip the round trip | 6.72 | 154.2 | 22.96x | 544 | 1,535 |
| + NZCV packed with lahf/setcc instead of pushfq/popfq | 6.64 | 154.1 | 23.21x | 544 | 1,535 |
| + ALU results accumulated in the destination home | 6.45 | 154.2 | 23.91x | 544 | 1,535 |
| final re-measurement (9 runs, median) | 6.36 | 155.0 | 24.37x | 544 | 1,535 |

qemu-aarch64 on the same host: **5.79 ms** (20 iterations) and **12.23 ms** (100 iterations), so
T1 is now 1.10x qemu on the gate and 1.75x qemu in steady state. The 100-iteration guest (the
same source built with `-DITERATIONS=100`) isolates steady state: **21.35 ms** versus 759.8 ms
for T0, 35.6x, and qemu's 12.23 ms.

The decoded-block cache was measured with the same test binary (the `ROX_T1_NO_DECODE_CACHE`
runtime kill switch, so code layout is identical) over 9 runs: the full T1 run is **6.20 ms**
with the cache and **6.20 ms** without, and `ROX_T1_PROFILE=1` translates in **2.08 ms** with
the cache versus **2.12 ms** without. The cache performs 583 decodes instead of 952 and serves
369 compile lookups from a decode that a flag summary already performed; a compile-only A/B of
the same 449-block corpus is 1.1% faster. The 20-iteration gate therefore stays
execution-dominated. The final `target/debug/rox` gate is **6.77 ms** (9-run median) against
qemu-aarch64 **5.97 ms**, i.e. 1.13x qemu, and T0 **155.8 ms**, i.e. 23.0x T0; the guest CRCs
are unchanged. `ROX_T1_PROFILE=1` prints the hit/miss/entry counters.

The 20-iteration guest also pays a fixed `3.7 ms of process start, ELF load and the one-off
translation of 424 blocks, which dilutes a translated-code change. The same binary on a
400-iteration guest (rebuilt with "cargo xtask coremark --iterations 400") isolates steady
state: **230.5 ms** with RegisterMap::memory_only versus **216.8 ms** with the static map, a
5.95% reduction in T1 wall time (T0 1248.6 ms, qemu-aarch64 34.4 ms). The map is therefore
worth about 4% on the 20-iteration gate and about 6% once the fixed cost is amortised.

Runs vary by a few percent (code placement and host noise); the last two rows are the same
binary measured minutes apart, and each before/after pair was measured by rebuilding once with
the relevant option defaulted off and once with it on.

The indirect-dispatch row deserves the details behind the block-call drop, because the
CLI-visible counter cannot show them. With the switch on and one extra in-process run of the
same guest (`T1::indirect_stats()`, since `JitStats` only reports executed blocks): 39 probe
sites emitted, **13,192 hits and 44 misses** (about one compulsory miss per site), 449 populated
slots (424 dispatcher translations plus 25 callees translated eagerly by call pairing). The 545
remaining executed blocks are therefore the cold entry of each translated block, not steady
state dispatch. An interleaved in-process A/B (15 runs each) put the two configurations at
12.85 ms (on) versus 12.91 ms (off), i.e. the 13,250 removed dispatcher round trips are worth
only about 0.4% on this guest: each one was already just a hash lookup, a 536-byte `CallFrame`
zero, a `call` and a `ret`. The structural value is that an indirect call no longer has a
runtime dispatch cost to optimise away.

`target/debug/rox` is a debug-profile binary, but the `dev` profile is built with
optimisations, so these are meaningful ratios, not a debug-build artefact.

Reading the table: the first big win was not an instruction template at all. The dispatcher
retries `T1::compile` for every PC without a block, and a refused block used to cost a full
fetch/decode/liveness scan on *every* execution (measured at `430 ns); remembering the refusal
turned that into a map lookup and made T1 faster than T0. Chaining then removed most of the Rust
dispatch. Flag work and operand folding only became visible once the remaining time was actual
translated code, and instruction coverage (bitfield, MADD, ADD/SUB extended, ADR/ADRP,
register-offset addressing, CCMP) removed almost all of the fallback.

### Where the code density went

The code-density pass started from a profile of the 449 blocks CoreMark translates: per-block
execution counts from `ROX_T1_COUNT`, `InstSpan` byte ranges from `ROX_T1_PROFILE`, and
instruction counts per span from the `ROX_T1_DUMP` disassembly. The top five costs were:

| inefficiency | measured cost before |
|--------------|----------------------|
| NZCV round trip at every block boundary | a block that read flags restored 12 instructions, and every predecessor materialised 17 more, two of them `pushfq`/`popfq` (the slowest instructions in the sequence); B.cond 21.0 host instructions per execution, CBZ 25.4, TBZ 37.0, RET 20.0, BL 18.7 |
| flag-neutral blocks paying that round trip | 301 materialisations and 261 restores over 449 blocks, although only 4 blocks actually read flags |
| a cycle in the liveness query | a neutral self-loop (the common "load; cbnz" list walk) answered "live", so its whole trip count paid the round trip |
| 64-bit immediates and scratch copies in ALU templates | logical shifted 4.52 instructions per execution, MADD 4.31, ADD/SUB immediate 1.48, bitfield 5.88 |
| unmapped-base loads/stores | 2.29 instructions per execution on average, 1-2 of them `mov rax, [rdi+off]` base reloads (x8/x19/x20/x22) |

What changed, in order, each measured on its own:

1. **Flag pass-through** (`Compiler::block_touches_flags`, `FlagAnalysis` cycle rule): a block
   that never reads or writes the flags restores nothing and materialises nothing, and the
   liveness query returns "not live" on a cycle instead of giving up. 13.86 ms -> 6.72 ms
   (2.06x) on the gate, 55.8 ms -> 22.1 ms on 100 iterations; `code_bytes` 115,154 -> 95,368
   (-17.2%), materialisations 301 -> 117, restores 261 -> 4, and B.cond 21.0 -> 14.9, CBZ
   25.4 -> 10.1, TBZ 37.0 -> 17.0, B 9.1 -> 4.0 instructions per execution.
2. **`lahf`/`setcc` NZCV pack** instead of `pushfq`/`popfq`: 11 instructions instead of 17
   per materialisation, `code_bytes` 95,368 -> 94,432 (-1.0%), 6.72 -> 6.64 ms (about 1%,
   inside run-to-run noise; kept because it removes two stack-engine operations per
   materialisation and is never slower).
3. **Accumulate ALU results in the destination home** (add/sub immediate and register, logical
   immediate and register, MADD/MSUB, CSEL/CSINC/CSINV/CSNEG): `mov home, [STATE+rn]; add
   home, [STATE+rm]` instead of a scratch copy plus a final move. `code_bytes` 94,432 ->
   93,864 (-0.6%), about 116 host instructions over the 449 blocks; wall time is neutral on
   CoreMark because its hot registers (x8, x19, x20, x22) have no home, so the win only lands
   on x0..x4-heavy code. It is kept because it is never slower and removes a copy from the
   dependency chain wherever it does fire.
4. **Cheaper compile path** (refusal cache consulted before any per-compile validation, and
   the register-map check hoisted into `T1::new`): translation 2.1-2.2 ms for 449 blocks, about
   2-3% of the translation time; kept as a clean-up rather than a measured win.

Overall, on the gate: static host instructions over the 449 CoreMark blocks 29,217 -> 20,996
(-28%), static code bytes 97,434 -> 76,108 (-22%), `T1Stats::code_bytes` 115,154 -> 93,864
(-18.5%), and dynamic host instructions (execution-weighted) 85.5M -> 63.0M (-26%).

Negative results, measured and reverted: three more homes (x8/x19/x20 in `r8`..`r10`) grew
`code_bytes` from 113,991 (+21%) and measured 1% slower. That experiment took `r10`, which
parks the `lahf` flag save, so it was also a different flag implementation; the two-home map
below re-measured the idea with the caller-saved save rule and the register-pressure profile
and does pay. An incremental flag summary that stops decoding at the first flag access changed
translation time by nothing (2.06-2.43 ms either way), so it was dropped rather than kept as
unmeasured complexity.

### Register residency: x19 and x20 in caller-saved homes

The static map was extended from x0..x4 + SP to two more homes after profiling what the guest
actually touches. `profile_register_pressure` (in `coremark.rs`) runs the guest in count mode
with the profiler on and joins each block's execution count with the per-instruction
`InstSpan::reads`/`writes` masks (`guest_effects` over the decoded operation). On the
20-iteration CoreMark guest (1.37M block executions) the unmapped registers rank:

| reg | reads | writes | total | reg | reads | writes | total |
|-----|------:|-------:|------:|-----|------:|-------:|------:|
| x19 | 478,509 | 148,935 | **627,444** | x9  | 77,532 | 22,606 | 100,138 |
| x5  | 379,456 | 210,362 | **589,818** | x21 | 75,865 | 13,401 | 89,266 |
| x6  | 169,952 | 18,710 | 188,662 | x23 | 78,206 | 4,649 | 82,855 |
| x20 | 153,419 | 21,752 | 175,171 | x22 | 51,285 | 11,241 | 62,526 |
| x8  | 135,772 | 13,398 | 149,170 | x7  | 134,300 | 11,555 | 145,855 |

x19 is the hottest, as before; x5 is close on raw uses but has the worst read/write ratio and
the shortest live ranges, and the A/B below shows it is the weaker home. x20 is only fifth by
raw uses but has a 7:1 read/write ratio and is a callee-saved guest local, so it wins the second
slot.

**The map.** x19 goes to `r8` and x20 to `r9`, the two caller-saved host registers that no
template uses (the others are `rax`/`rcx`/`rdx` scratch, `r10` the `lahf` parking slot,
`r11` the indirect target/writeback address, `rdi` state, `rsi` frame, `rsp` stack). A
caller-saved home is **not pushed**: the Rust caller of `run_block` cannot expect `r8`/`r9`
to survive, so `home_masks` filters the push/pop pair by the host register
(`Compiler::home_is_callee_saved`) while still loading it at the root and spilling it at the
shared epilogue. The inter-block contract is unchanged: a chained jump, a paired `BL` and a
shadow-map probe all enter the body, where the caller-saved homes are already live; a
non-chained exit stores them to `CpuState` before returning. No shuffle is added to any edge.

**Measured.** `bench_register_map_ab` interleaves every candidate in one process and rotates
the order each round. Three 51-round sessions at 20/100/400 iterations (min-max of the session
medians):

| map | 20 iters | 100 iters | 400 iters | code bytes |
|-----|---------:|----------:|----------:|-----------:|
| x0..x4 + SP | 0.00% | 0.00% | 0.00% | 87,961 |
| + x19 | -0.3 to -2.7% | -0.8 to -2.4% | -1.6 to -3.3% | 93,644 |
| + x19, x5 | -0.9 to -1.6% | -2.5 to -5.2% | -2.9 to -3.1% | 96,943 |
| **+ x19, x20 (default)** | **-0.8 to -1.4%** | **-3.3 to -6.2%** | **-3.2 to -4.4%** | **99,539** |
| + x19, x23 | -0.7 to -1.6% | -0.7 to -3.5% | -1.9 to -2.1% | 99,993 |
| + x19, x20, x5 (`r10`) | +7.8 to +10.3% | +14.5 to +15.8% | +18.0 to +19.7% | 102,774 |

x19+x5 and x19+x20 are within noise of each other at 100 iterations, but x19+x20 is consistently
ahead at 400, where the execution win dominates the fixed cost.

The third home is a measured loss because it must take `r10`: `lahf_flag_save_ok` then falls
back to the exact `pushfq`/`popfq` pair, and the flag-save section above measured that form
14-17% slower. `r11` cannot be a home (indirect target and writeback address), and the
System V callee-saved registers already hold x0..x4/SP.

The instruction-count cross-check joins the count-mode profile with the `ROX_T1_DUMP`
disassembly per `InstSpan`: **24.93M -> 24.37M dynamic host instructions (-2.27%)**, with
load/store 2.71M -> 2.36M (-12.9%), logical 1.89M -> 1.76M (-6.9%), `CBZ/CBNZ` 4.02M -> 3.99M
and `TBZ/TBNZ` 94.7k -> 86.1k. Code bytes grow 13.2% (the two extra loads/stores in every
root/epilogue sequence), and chained translation moves by about 0.02 ms, so the gain is
execution, not translation. On the CLI the 20-iteration gate is fixed-cost/translation bound
and the map is inside its noise; at 100/400 iterations the current binary measures 9.66 ms and
25.97 ms against qemu-aarch64's 12.32 ms and 35.78 ms (1.28x and 1.38x).

The home set is part of `T1Config::fingerprint` (via `RegisterMap::fingerprint`), so a
persistent cache trained under the old map is rejected instead of executed against the new body
entry contract. `CODEGEN_VERSION` stays 4 because the frame layout did not change;
`tests/persist.rs` pins the fingerprint difference and the import/replay path.

### The block-local value cache: designed, measured, off by default

`T1Config::value_cache` (`crates/rox-t1/src/value_cache.rs`) is the measured answer to "keep the
unmapped guest registers in host registers for a block". It is **off by default**, not because it
is wrong but because it is neutral on this workload; the machinery, its counters and its
differential tests stay in the tree as the opt-in knob for loads where it does pay.

**Design.** Only guest registers without a static home are candidates, and only x5..x11 and
x19..x24 are on the list. The cache borrows up to `r8`..`r10` -- the caller-saved registers no
template touches (`rax`/`rcx`/`rdx` are results and addresses, `r11` the indirect target and
writeback address, `rdi` the state pointer, `rsi` the call frame, `rbx`/`rbp`/`r12`..`r15` the
callee-saved static homes) -- so a block never has to save them. The shipped map gives `r8`/`r9`
to x19/x20, leaving one slot; `tests/value_cache.rs` pins the pre-x19/x20 map so the
three-slot shapes stay covered. There are three slots, allocated first-come with no
eviction, and nothing is carried across a block boundary.

**When a register is promoted.** Lazily, at a site that *needs* the value in a host register -- an
address base (`base_reg`) or a store source (`emit_store`) -- and only when a later instruction
of the same block needs it there again (`Compiler::later_use`, computed on demand from the
remaining decoded instructions, so a block with no such site pays nothing). That condition is what
makes a promotion free rather than merely neutral: it replaces the `mov` the template would have
emitted anyway, and every later materialising use saves one instruction. A register that the block
also *writes* becomes dirty and costs one write-back at every exit, so it needs two later
materialising uses instead of one. Writes to uncached registers stay plain `CpuState` stores, and
a slot whose register is no longer needed is dropped rather than kept dirty. Every template keeps
its memory-operand fallback, so correctness never depends on a promotion firing; a missed hint only
means "not promoted".

**Flush points.** Every dirty slot is written back at every path out of the block: a chained or
unchained direct exit (`emit_exit`), both arms of a conditional exit (the cache state is
snapshotted and restored across the two arms, exactly like the flag state), an indirect exit before
the shadow-map probe (`emit_exit_reg`), a paired `BL` before the host `call` -- after which the
caller's cache is reset, because the callee is a separately compiled block that owns those host
registers now -- and a paired `RET` before the host `ret`. Syscall, halt, the dispatcher exit and
the T0 fallback all sit behind one of those. `Compiler::state_mem` asserts in debug builds that no
template reads `CpuState` behind a cached register, which is what keeps a new template honest.

**Measurement** (same binary, interleaved A/B, 31 rounds, this host):

| metric | cache off | cache on |
|--------|-----------|----------|
| promotions / write-backs, 449 CoreMark blocks | 0 / 0 | 31 / 19 |
| code bytes (count-mode profile) | 74,782 | 74,535 (-0.33%) |
| code bytes (chained, in-process) | 93,378 | 93,145 (-0.25%) |
| dynamic host instructions in the template bodies | 29,027,704 | 28,988,095 (-0.14%) |
| 20-iteration gate, median of 31 | 4.906 ms | 4.956 ms (+1.0%) |
| 400-iteration guest, median of 31 | 71.62 ms | 71.31 ms (-0.4%) |

The steady state gains a little and the 20-iteration gate loses a little, because translation grows
by `0.09 ms over the 449 blocks (+6% of translation time) and the gate only has `3.7 ms of fixed
cost to absorb it. The ceiling is structural: `load/store` drops 262,733 dynamic instructions and
the exits add 236,640 back, because an unmapped register already folds into an x86 memory operand
(`add rax, [rdi+off]` is one instruction, with or without a cache), so only an address base or a
store source can be improved at all -- and the one hot block that improves (CoreMark's `0x400d14`,
118k executions) saves one instruction of fourteen while paying a write-back on its `CBZ` exit.
Two earlier policies were measured and rejected as well: promoting on any later mention (89
promotions, +0.17% dynamic instructions, +3.1% wall) and promoting at every materialising site
without the write-back rule (13 promotions, -0.09%, +2.0%). With `value_cache = false` the
generated CoreMark code is byte-identical to the pre-change dump, so the switch costs nothing.

### Template shape: the move selector, the in-place ALU and the home masks

The profile put three template-shape costs ahead of anything else that was left: an ORR with
`XZR` (a move) emitted as `mov $0` / `or` / `mov`, an in-place 32-bit ALU op on an unmapped
register emitted as load / op / 8-byte store, and a 12-instruction root prologue plus a
13-instruction epilogue. Each was fixed and measured on its own; the numbers below are
`ROX_T1_COUNT` profiles (count mode, so every block is its own invocation) and `T1Stats`
code bytes, all on the same 449-block CoreMark corpus.

| state | code bytes (count mode) | dynamic body instructions | move template, instructions/execution |
|-------|------------------------|---------------------------|----------------------------------------|
| before | 74,782 | 29,027,704 | 2.71 |
| + move selector | 73,619 (-1.6%) | 28,536,174 (-1.7%) | 1.67 |
| + in-place ALU fold | 73,443 (-1.8%) | 28,270,821 (-2.6%) | 1.67 |
| + per-block home masks | 49,270 (-34.1%) | 28,308,203 (-2.5%) | 1.67 |

**Move selector.** A64 has no separate move: `mov Rd, Rm` is `ORR Rd, XZR, Rm`, `neg Rd, Rm`
is `SUB Rd, XZR, Rm`, `mov Rd, SP` is `ADD Rd, SP, #0`, and `AND`/`BIC`/`ORN`/`EON` with
an `XZR` operand collapse to zero, a copy, all ones or a complement. `Compiler::emit_move`
recognizes those aliases before the generic template and emits the copy itself: a move between
two unmapped guest registers becomes `mov rax, [STATE+rm]; mov [STATE+rd], rax` (two host
instructions instead of three) and a move from a static home is one store. W moves keep the
zero-extension rule through 32-bit host operations, a 32-bit self-copy on an unmapped register
is a single 4-byte zero store to the upper half, and the classifier is shared with
`clobbers_flags` so a flag-clean copy is not wrapped in `pushfq`/`popfq`. Flag-setting forms
(`ANDS`, `ADDS`, `SUBS`, `TST`) deliberately stay on the generic template, which is what
produces their NZCV. On CoreMark this cut the `mov` template from 2.71 to 1.67 host
instructions per execution and 1.26M dynamic instructions to 775K; code bytes fell 1.6%.

**In-place ALU.** An unshifted in-place operation whose second operand also lives in
`CpuState` used to load that operand into a scratch register first. `alu_guest_inplace_reg`
folds it into the ALU instruction (`add [rdi+rn], rsi` for a 64-bit destination) and, for a
32-bit destination, loads once, operates at 32 bits (which zeroes the upper half) and stores
once instead of load / copy / op / store. The 32-bit in-place `ADD/SUB` template dropped from
2.16 to 1.41 instructions per execution and the 64-bit one kept its memory form; the category
fell 266K dynamic instructions.

**Per-block home masks.** `HomeMasks` (compiler.rs) records, per block, which static homes the
root prologue must load (read before written, in instruction order), which the epilogue must
spill (written), and which the push/pop pair must cover (loaded or written, because loading a
home clobbers the caller's host register just as writing it does). With chaining on the answer
is still "all of them": every chained, paired and shadow-map edge enters the successor's body,
which by contract expects all static homes live, and the last block of a chain must spill
whatever any earlier block wrote. The masks therefore only take effect with
`T1Config::chain = false` (one block per `run_block`), where the prologue and epilogue belong to
the same invocation; the chained gate's prologue and epilogue are unchanged and its code bytes
only move with the shorter templates (93,378 -> 92,047, -1.4%). In count mode the masks remove
most of the 449 prologues and epilogues, which is the -34% code size above and the reason
`ROX_T1_COUNT` profiles before this change overstated the per-block prologue.

**Measurement caveat.** The 20-iteration gate is `6.5ms and dominated by process start, ELF
load, translation and I-cache placement; an interleaved A/B of 101 runs put the change at
+0.5% (median) with a 1.4% spread between two builds that generate *identical* chained code
(the masks only differ when chaining is off), so the gate is noise-bound here. The reliable
results are the deterministic ones above: -2.5% dynamic body instructions, -1.4% chained code
bytes, -34% count-mode code bytes. All 449 blocks still translate, the CoreMark CRCs are
unchanged, and the new `move_shapes.rs` plus ten `home_masks` unit tests pin every shape
against T0.

### Minimal bitfield, addressing and compare templates

The next profile pass attacked the three families the template-shape work left as the top
template costs, each measured on its own on the same 449-block `ROX_T1_COUNT` corpus
(dynamic body instructions from the `InstSpan` byte ranges joined with the per-block
execution counts, code bytes from `T1Stats`):

| state | bitfield (per exec) | load/store (per exec) | CMP (per exec) | total body dyn | count code bytes |
|-------|---------------------|-----------------------|----------------|----------------|------------------|
| baseline | 2,193,277 (5.88) | 3,039,088 (2.29) | 711,739 (2.02) | 28,308,203 | 49,270 |
| + minimal bitfields | 1,124,129 (3.01) | 3,039,088 (2.29) | 711,739 (2.02) | 27,236,182 | 47,667 |
| + scaled addressing | 1,124,129 (3.01) | 2,552,407 (1.92) | 711,739 (2.02) | 26,735,256 | 47,289 |
| + direct CMP | 1,124,129 (3.01) | 2,552,407 (1.92) | 365,970 (1.04) | 26,389,626 | 47,156 |

Overall the counted corpus drops 28,308,203 -> 26,389,626 dynamic body instructions (-6.8%)
and 49,270 -> 47,156 code bytes (-4.3%). With chaining on, `T1Stats::code_bytes` falls
92,047 -> 89,898 (-2.3%) and translation is 2.36 ms over 426 blocks (2.45 ms before). The
20-iteration gate sits at 6.4-6.7 ms across repeated 9-run medians (6.66 ms before this
work) and qemu-aarch64 at 5.4-5.7 ms, i.e. about 1.18x qemu against 1.21x before; the gate is
fixed-cost bound (process start, ELF load, translation) and the host varies by up to 5% run to
run, which is larger than the change, so the deterministic profile numbers are the ones to
compare between builds. The guest CRCs are unchanged and `tools/e2e.sh` is 24/24. Every fix was
committed separately with its own before/after. On the steady-state 100-iteration guest the same binary runs in 20.58 ms against
qemu's 11.70 ms (1.76x), the same ratio as before this work: the counted instruction
reduction is a few percent and the wall-clock timings move by about that much, inside the
run-to-run noise.

**Bitfields (`bitfield_shape`, `emit_bitfield_*`).** Every SBFM/UBFM/BFM encoding is
classified into the shortest x86 form, and the classifier is shared with `clobbers_flags` so
emission and flag bookkeeping cannot disagree. An in-place operation (`Rd == Rn`) whose
destination has a home updates that home directly; an `immr == 0` extend alias is one
`movzx` / `movsx` / `movsxd` read straight out of the source's `CpuState` slot (and is
flag-clean, so it loses its `pushfq` / `popfq` pair); `UBFX` / `LSR` drops the mask when the
field reaches the top; `SBFX` / `ASR` is `sar` alone for a top field, otherwise the `shl` /
`sar` pair at different amounts; `SBFIZ` is the same pair without the mask, and `LSL` is a
single `shl`; `BFI` / `BFXIL` keep the clear-and-or form with one instruction fewer at either
end of the register; and a W form works at 32 bits throughout, which is both the correct
zero-extension and one instruction cheaper than a 64-bit result plus an explicit mask.

| alias | before | after | remaining |
|-------|--------|-------|-----------|
| `sbfx` | 7.00 | 4.00 | two shifts + the flag pair |
| `lsr` | 6.86 | 3.12 | shift + flag pair (or shift + store) |
| `ubfx` | 4.00 | 2.51 | shift + mask |
| `sxth` | 6.47 | 1.07 | one `movsx` |
| `sxtw` | 6.00 | 1.00 | one `movsxd` |
| `ubfiz` | 5.00 | 3.99 | mask + shift + store |
| `bfxil` | 7.00 | 5.00 | copy + extract + clear + or |
| `lsl` | 5.92 | 3.16 | shift + flag pair |
| `asr` | 8.00 | 1.00 | one `sar` |

**Loads and stores (`emit_address`).** A register-offset access folds its A64 extend and
shift into an x86 SIB operand: `uxtw` / `sxtw` / `uxtb` / `uxth` / `sxtb` / `sxth` are one
`movzx` / `movsx` / `movsxd` into the index register, an identity extension (LSL or SXTX)
uses a guest home directly as the index with no move at all, and the S=1 scale becomes the
SIB scale instead of a separate shift. The shapes only use mov-class instructions and `lea`,
so they are flag-clean. An indexed pre/post writeback whose base has a home and whose
transfer register does not alias it updates the home in place with one `lea` before the
access (pre) or after it (post) instead of computing an address into `r11` and copying it
back; aliasing accesses (`ldr x0, [x0], #8`, a store of the base, and the same for pairs)
keep the precomputed writeback because the architectural writeback wins over the loaded
value, and a post-index with a zero immediate skips the writeback entirely.

Per mnemonic: `ldrsh` 3.31 -> 2.57, `ldr` 1.61 -> 1.48, `str` 2.65 -> 2.39, `ldrb` 1.92 ->
1.46, `strh` 2.23 -> 1.66, `ldrh` 2.64 -> 1.86; the register-offset shapes are 4.00 -> 3.00
(`ldrsh`) and 4.00 -> 2.56 (`ldr`), indexed byte loads 3.00 -> 2.00, and the pair forms
4.80 -> 4.40. What is left on the hot `ldrsh w4, [x8, w0, uxtw #1]` loop is the base load,
the signed load from `[base + index*2]` and the `CpuState` write-back of the destination:
three instructions, which is the floor without a home for the destination.

**Shifted-register CMP (`emit_addsub_reg`).** CMP writes no guest register, so an unshifted
form compares whichever operand already lives in a host register against the other operand's
memory form: `cmp r15d, 0xa0(%rdi)` when the first side has a home, `cmp 0xb8(%rdi), r15d`
when the second does, one `mov` plus a memory compare when neither does, and `cmp dst, 0` for
XZR. A shifted CMP still has to materialise the shifted operand (x86 has no shifted compare),
which is its floor at three instructions.

### Direct conditional exits: the tuple instead of EFLAGS

The exit-path profile left `B.cond` as 47% of every dynamic host instruction, and the shape of
the cost was static-weighted arms: 4.89M of its 12.55M instructions were NZCV packs, one per
exit arm whose successor reads flags. A block whose *only* flag read is its terminating
conditional branch never needs the flags in EFLAGS at all: `CpuState::nzcv` already holds N, Z,
C and V in bits 31..28, and every Arm condition is a function of those four bits. So the block
is now entered with the tuple authoritative (`Flags::Parked`) and decides its condition in
place, with no unpack at the entry and no pack at either exit.

**Lowering** (`direct_cond`, `emit_direct_cond_exit`). `CpuState::nzcv` is little-endian, so
its most significant byte (`NZCV_OFF + 3`) has N at bit 7, Z at 6, C at 5 and V at 4:

| condition | emitted | instructions |
|---|---|---|
| `EQ`/`NE`, `CS`/`CC`, `MI`/`PL`, `VS`/`VC` | `test byte [rdi+nzcv+3], mask` + `jcc` | 2 |
| `HI`/`LS` (`C && !Z`) | `movzx eax, byte [nzcv+3]`; `and eax, 0x60`; `cmp eax, 0x20`; `jcc` | 4 |
| `GE`/`LT` (`N == V`) | `mov eax,[nzcv]`; `shl eax,3`; `xor eax,[nzcv]`; `jcc` on SF | 4 |
| `GT`/`LE` (`Z == 0 && N == V`) | the `Z` test, then the `N ^ V` test | 6 |
| `AL`/`NV` | a plain exit | 0 |

The `GE`/`LT` trick is worth spelling out: shifting V (bit 28) left by three puts it under N
(bit 31), so bit 31 of `(nzcv << 3) ^ nzcv` is exactly `N ^ V` and SF answers the condition.
It reads only that bit, so it is immune to whatever else the tuple word holds. `GT`/`LE` send
the `Z` test to either arm (`GT` to the fallthrough, `LE` to the taken one) and then repeat
the sign test, so each still ends in one branch per test.

`CBZ`/`CBNZ` do not read flags; their test now uses the guest value where it lives (`test r,r`
for a home, the `CpuState` slot as the compare operand for an unmapped register, no test at all
for XZR). `TBZ`/`TBNZ` use one `bt r/m64, imm8` (`0F BA /4`, spelled out in
`Compiler::emit_bt` because rox-asm has no bit-test helper) for every bit 0..63, straight out of
a home or out of `CpuState`, instead of a mask immediate that could not even express bit 31.
`bt` leaves OF/SF/ZF/AF/PF undefined, so it is only used where the guest flags are parked or
dead; the flag-live case keeps its `pushfq`/`popfq` form. The NZCV pack also lost one
instruction: `lahf` + one `shl 16` replaces `shr 8` then `shl 24`, one serial step earlier.

**Per-exit counts** (449-block CoreMark corpus, `ROX_T1_COUNT` + `ROX_T1_PROFILE` spans joined
with the `ROX_T1_DUMP` disassembly; each block disassembled from its own entry so the sweep
cannot drift across a block boundary):

| op | baseline | + direct conditions | + value tests and the shorter pack |
|---|---|---|---|
| `B.cond` | 14.87 (`test` sometimes, pack 11) | 14.93 | **14.41** |
| `CBZ`/`CBNZ` | 10.05 | 10.05 | **10.05** (828 -> 822 static) |
| `TBZ`/`TBNZ` | 11.96 | 11.96 | **11.00** |
| `B` / `RET` / `BL` / `BLR` | 4.00 / 5.00 / 6.03 / 7.00 | unchanged | unchanged |
| whole corpus, dynamic | 26,363,306 | 26,415,152 | **25,962,346** (-1.52%) |
| whole corpus, static | 8,350 | 8,344 | **8,202** |
| `T1Stats` packs / restores | 117 / 4 | 115 / 0 | 115 / 0 |
| dynamic pack instructions | 4,890,000 (18.5%) | 4,885,000 | **4,445,000 (17.1%)** |
| code bytes, count / chained | 47,156 / 89,898 | 46,996 / 89,730 | **46,506 / 89,182** |

The middle column is why the static-weighted metric is not the whole story: `B.cond` goes *up*
by 0.4% because the tuple test adds one instruction to each of the four reader-first blocks,
while the eleven-instruction entry restore it removes lives in the prologue, which is outside
every `InstSpan`. The wall-clock A/B (below) says the change is a win, and the restore is the
reason: it is a fifteen-instruction serial sequence ending in `pushfq`/`popfq`, paid on every
entry to those four blocks (17,286 times per 20-iteration run). `T1Stats` counts the effect the
spans cannot: restores 4 -> 0 and packs 117 -> 115, of which 4 were prologue restores.

**Timing.** The CLI gate is fixed-cost bound and the host drifts by up to 2% between builds, so
the reliable number is the in-process interleaved A/B
(`cargo test -p rox-t1 --test coremark -- --ignored --nocapture bench_direct_conditions_ab`,
31 rounds, same binary, only the switch flipped):

| guest | switch on | switch off | delta |
|---|---|---|---|
| `coremark` (20 iterations) | 4.839 ms | 4.964 ms | **-2.52%** |
| `coremark100` (100 iterations) | 19.067 ms | 19.340 ms | **-1.41%** |
| `coremark100`, both commits | 18.633-18.739 ms | 18.960-19.003 ms | **-1.4 to -1.7%** |

The nine-run CLI gate over the same builds sits at 6.2-6.8 ms against qemu-aarch64's 5.1-6.1 ms
(the qemu figure itself moved 2% between sessions) and T0's 155-158 ms, i.e. 23-24x T0 and about
1.1-1.2x qemu, which is the same band as before this work: the 20-iteration gate is 3.7 ms of
process start, ELF load and translation, so it cannot resolve a change this size. The 100-iteration
guest is 36.5x T0 and 1.75-1.83x qemu.

**Two measurement lessons.** First, instruction count is not time: padding a chained `jmp` to a
4-byte-aligned displacement with `nop`s costs 1.37M executed instructions per 20-iteration run,
and replacing those `nop`s with ignored `REX` prefixes (same bytes, same alignment, no extra
instruction) measured **0%** - `nop`s are eliminated at rename. Second, do not point valgrind at
the CLI gate: under valgrind's address space the chain probing fails (the same run reports
743,877 executed blocks instead of 548), so a callgrind profile attributes the run to
`rox-cli`'s `HashMap` dispatch and none of that is representative of the native gate.


### Flag-save coalescing and the `lahf` form

With the templates dense and the exits mostly chained, a fresh 100-iteration profile (callgrind
count mode joined with `ROX_T1_COUNT` execution counts and the `ROX_T1_DUMP` disassembly) put
**2,458,399 `pushfq` and 2,458,399 `popfq` instructions per 100 iterations** in the hot
translated blocks, almost all around the CRC loops. The shape is a flag producer, several
instructions that clobber EFLAGS without reading it, and only then the `b.ne` that consumes the
producer: each clobbering instruction was wrapped in its own stack pair.

Two changes, each with a kill switch:

* **Coalesce the run** (`T1Config::coalesce_flag_saves`). The first clobbering instruction pushes
  once; the save is restored before the first flag reader, flag producer or terminator. The saved
  producer polarity is kept in `FlagSave`, so a carry-reading consumer still normalises exactly
  as it did without the save. A run of five clobbers drops from five pairs to one. Remaining
  pairs, 100 iterations: **586,916**.
* **Use `lahf`/`sahf` when V is unobserved** (`T1Config::lahf_flag_saves`). If the block's only
  flag read is its terminating `B.cond`, both exits need no pack, the condition does not read V
  and the value cache is off, the flags are saved with `lahf` + a copy of RAX in `r10` and
  restored with `mov rax,r10; sahf`. `sahf` does not restore OF, hence the V restriction. This
  removes the stack-engine traffic entirely for the CRC loops. Remaining pairs, 100 iterations:
  **302,084**; 285,000 executed `lahf` saves.

Interleaved in-process A/B (31 rounds, same binary, one switch flipped):

| change | guest | off | on | delta |
|---|---|---|---|---|
| coalescing | 20 iterations | 5.038 ms | 3.106 ms | **-38.4%** |
| coalescing | 100 iterations | 18.427 ms | 8.652 ms | **-53.1%** |
| coalescing | 400 iterations | 67.681 ms | 28.908 ms | **-57.3%** |
| `lahf` (coalescing on) | 20 iterations | 3.174 ms | 2.924 ms | **-7.9%** |
| `lahf` (coalescing on) | 100 iterations | 8.516 ms | 7.304 ms | **-14.2%** |
| `lahf` (coalescing on) | 400 iterations | 28.909 ms | 24.011 ms | **-16.9%** |

The instruction count explains almost none of this: coalescing removes 3.7M of 146.7M dynamic
generated instructions (-2.5%) but 57% of the wall time. The pair is a serialising stack-engine
operation; the runs around it are not. This is the same lesson as the old `pushfq`/`popfq` NZCV
pack: count instructions, but trust wall time for stack traffic.

After both changes, nine-run CLI medians on the same host:

| guest | T1 | qemu-aarch64 | T0 | T1 vs qemu |
|---|---|---|---|---|
| 20 iterations | 5.07 ms | 5.50 ms | 176.1 ms | **1.08x faster** |
| 100 iterations | 9.36 ms | 11.02 ms | 861.6 ms | **1.18x faster** |
| 400 iterations | 26.16 ms | 32.06 ms | (budget) | **1.23x faster** |

The 20-iteration gate is **34.7x T0**, the 100-iteration steady state **92.1x T0**, and the
CoreMark CRCs and e2e 36/36 are unchanged.

The next steady-state costs are now the ordinary templates rather than stack traffic: over 100
iterations the counted corpus is `B.cond` 29.2M dynamic host instructions (20.3%, 7.08M of them
NZCV packs), loads/stores 12.7M (8.9%), `CBZ/CBNZ` 11.9M (8.3%), logical shifted 7.1M, ADD/SUB
immediate 5.2M and bitfield 4.5M. Translation is 1.9 ms of the 7.3 ms in-process 100-iteration
run, so it is also visible at that length. The remaining 302k stack pairs are in blocks that do
not satisfy the `lahf` restrictions (a V-reading condition or an exit that needs a pack); making
those cheaper needs either a way to restore OF without `popfq` or a flag value that can be packed
before the clobber run.

### Translation: the memo, pre-encoded homes, compact exits and the refused-block split

The flag-save work left translation as the largest fixed cost: on the same host a 20-iteration
in-process run took **2.86 ms, of which 1.67 ms was translation**, and a 100-iteration run **7.39
ms, of which 1.88 ms was translation**. A callgrind profile of `T1::compile` alone
(`--toggle-collect='*T1::compile*'` on `bench_translate_once`, so the guest run, cache
allocation and test harness are excluded) split the 449-block corpus into assembler encoding
(~45%: `enc_imm`, `mov_rm`, `mov_mr`, `plan_rm`), cross-block flag liveness (18%), decode
(10%), chain publication (6%) and per-block setup/allocation (8%). Four things fell out of that:

* **Pre-encode the fixed home sequences** (`T1Config::precompute_home_sequences`). With chaining
  on every block's root prologue and shared epilogue move the same six guest homes: 25 of the
  ~49 host instructions a block emits, byte-identical across all 460 blocks. They are now built
  once per translator with the same assembler calls and emitted with `raw`, which is checked to
  be byte-identical by `precomputed_home_sequences_generate_identical_bytes`.
* **Split a block before an instruction T1 has no template for**
  (`T1Config::split_at_unsupported`). A block containing one SIMD/multiply-long/divide
  instruction used to be refused whole, so the dispatcher ran every instruction before it under
  T0, one fallback step each. CoreMark's `core_bench_state` entry block alone cost about twenty
  T0 steps per call for three vector instructions. Decoding now stops before the first
  unsupported instruction (`decode_block_into`): the prefix compiles as a normal fall-through
  block, the unsupported instruction takes its one T0 step, and the rest of the function
  compiles normally. On 100 iterations the T0 fallback drops from **7,325 steps / 0.33 ms to
  1,239 steps / 0.10 ms**, and the dispatcher block calls from 8,194 to 2,515. A block whose
  *first* instruction is unsupported is still refused whole.
* **Compact cold exits** (`T1Config::compact_exits`). A chainable exit's cold stub is dead when
  the site is patched, but it is still emitted. It now writes the guest PC with one
  `mov qword [state+pc], imm32` when it is a non-negative 32-bit address (the normal case for
  an ELF guest) and zeroes `eax` with `xor` for the `NextPc` code, saving two instructions and
  ~3.4% of code bytes per exit sequence. A PC above 2 GiB keeps the original `movabs` form.
* **Memoise cross-block flag liveness** (`T1Config::cache_flag_liveness`). The analysis used to
  drop its live-in map on every new summary, so a block that is the successor of many
  predecessors (CoreMark's `core_state_transition` comparison chain) was re-walked for each of
  them. The memo now survives unrelated compiles; the 20-iteration guest visits **1,300 block
  summaries instead of 2,085**. It is still dropped while caller-continuation liveness is on,
  because a new predecessor edge can change a trusted-return answer.

Two smaller fixes came from the same profile: `IndirectMap::bind` no longer writes the whole
1 MiB dispatch table again on the first compile (`IndirectMap::new` already zeroed it and a
reset zeroes it), and the predecessor/call-edge maps are not built at all when caller liveness
is off, since nothing reads them then. The chain site's zero-displacement `jmp` is emitted
directly instead of through a label/fixup, and the assembler gets a 256-byte capacity.

Interleaved in-process A/B, 31 rounds, same binary, one switch flipped (medians; negative is
faster):

| change | 20 iters | 100 iters | 400 iters | translate @100 | code size |
|---|---|---|---|---|---|
| pre-encoded homes | **-5.2%** | **-2.5%** | -0.5% | **-12.6%** | 0 |
| split at unsupported | **-4.8%** | **-7.7%** | **-7.4%** | **-15.8%** | +2.6% |
| compact exits | +1.2% | +1.5% | +0.3% | -0.4% | **-3.4%** |
| liveness memo | +1.3% | -1.0% | -0.4% | +1.4% | 0 |

The compact-exit and memo rows are wall-clock noise (±1.5% between two 31-round medians) but are
kept as clearly neutral: the compact form is 3.4% smaller code and the memo does 38% less
analysis work, and neither ever generated different code. `tests/coremark.rs` has
`bench_precompute_homes_ab`, `bench_compact_exits_ab`, `bench_flag_liveness_ab` and
`bench_split_unsupported_ab`; the matching runtime kill switches are
`ROX_T1_NO_PRECOMPUTE_HOMES`, `ROX_T1_NO_COMPACT_EXITS`, `ROX_T1_NO_CACHE_FLAG_LIVENESS` and
`ROX_T1_NO_SPLIT_UNSUPPORTED`.

Together, in-process medians go from **2.86 ms to 2.22 ms at 20 iterations** (translate 1.67 ->
1.12 ms) and **7.39 ms to 6.34 ms at 100 iterations** (translate 1.88 -> 1.20 ms). Nine-run CLI
medians on the same host, with the pre-change binary built from the same commit:

| guest | before | after | delta | qemu-aarch64 | T1 vs qemu | T0 |
|---|---|---|---|---|---|---|
| 20 iterations | 6.02 ms | **4.93 ms** | **-18.0%** | 5.94 ms | **1.20x faster** | 181.0 ms (36.7x) |
| 100 iterations | 10.12 ms | **9.01 ms** | **-11.0%** | 11.28 ms | **1.25x faster** | 876.2 ms (97.3x) |
| 400 iterations | 27.42 ms | **24.70 ms** | **-9.9%** | 33.23 ms | **1.35x faster** | (50M-step budget) |

The CoreMark CRCs match qemu-aarch64 exactly: 0x4983 (20), 0x988c (100) and 0x25b5 (400);
`tools/e2e.sh` is 36/36 and the whole `cargo test -p rox-t1` suite is green, including the new
`cached_flag_liveness_matches_the_per_query_analysis`,
`precomputed_home_sequences_generate_identical_bytes`,
`the_unsupported_split_kill_switch_refuses_the_whole_block` and
`the_compact_exit_kill_switch_is_differentially_equivalent` tests.

The next bottleneck is still the flag pack. 708k packs per 100 iterations at ten instructions
each are **7.08M instructions, about 11% of the ~63M chained body instructions**, and `B.cond`
as a whole is 9.2M. The per-bit live-mask pack below shrinks the 12% of packs whose successor
only tests a subset; the other 88% are full packs for a successor whose only flag consumer is a
return the caller-set analysis cannot prove dead (the caller-continuation check is still a
measured loss, and that is the next thing to attack: a *per-call-site* liveness byte rather than
the current global bit). Loads and stores (12.7M, 23%) remain the largest template family but
the block-local value cache still loses (enabling it disables the `lahf` flag save, measured
+15-20% wall).

### The per-bit live-mask pack: what a pack site actually needs

`ROX_T1_COUNT=1 ROX_T1_EDGES=1 ROX_T1_PROFILE=1` now prints the pack profile: `flag need <pc>
<mask>` per block and `flag exit <pc> <successor> <mask>` per direct exit. Joining that with the
execution counts and the edge list attributes every executed pack to its successor. On the
20-iteration gate, over the 826,086 executions of an exit out of a flag-*writing* block:

| successor need | mask | exits | share | pack |
|---|---|---|---|---|
| nothing (writes before reading) | `-` | 683,872 | 82.8% | elided |
| all four bits (reaches a return, syscall or indirect exit) | `NZCV` | 124,929 | 15.1% | 9-10 host instructions |
| `C`+`Z` (a `B.LS` chain in `core_state_transition`) | `CZ` | 17,281 | 2.1% | 7 |
| `Z`+`N`+`V` (a `B.LE`) | `NZV` | 4 | 0.0% | 7 |

Statically the corpus has 242 exit packs: 239 full, 2 `CZ` and 1 `NZV`. So the mask analysis
narrows **12% of the executed packs** and 1.2% of the static ones. The rest are full packs for a
successor that ends in a return, which is the shape the caller-set analysis cannot prove dead
(below): a return may observe all four bits, so its predecessor must write all four.

**Design.** [`FlagMask`] is a four-bit set in NZCV nibble order (N = 8, Z = 4, C = 2, V = 1), and
[`FlagNeed`] is that mask plus two qualifiers: whether the pack is conditional on the
caller-liveness byte, and whether some *guest instruction* reads the bits (which is what turns
that byte on). The analysis answers a mask instead of a boolean:

```text
need(B) = 0                                   if B writes the flags before reading them
        = ALL                                 if B unpacks the tuple into EFLAGS at its entry
        = read_mask(B) | join need(successor) otherwise
```

`read_mask` collects the bits of each flag-reading instruction before the first write, using the
condition's own bits: `Z` for `EQ`/`NE`, `C` for `CS`/`CC`, `N` for `MI`/`PL`, `V` for
`VS`/`VC`, `C`+`Z` for `HI`/`LS`, `N`+`V` for `GE`/`LT`, `Z`+`N`+`V` for `GT`/`LE`.
An `MRS` of `NZCV` or an unallocated encoding reads all four.

The soundness rules are the interesting part, because a tuple that holds only some bits is only
safe where no reader can observe the others:

* a block that restores flags at its entry (`popfq`) reads all four, so its predecessors pack all
  four - `read_mask` is recorded with a `restores` flag and the query answers `ALL` for it. This
  is also what keeps a *partial* tuple out of EFLAGS, where garbage would silently steer a
  template's `cmov` or `jcc`;
* a parked entry carries the live-in mask in the `Flags::Parked(mask)` state, and a debug assert
  checks that every exit on the way out only asks for a subset of it;
* the pack writes the masked bits and **zeroes the rest of the word**, which is sound because
  the mask is exactly the set of bits any reader can observe before overwriting the flags;
* a boundary (syscall, halt, indirect exit, untrusted return) still needs all four bits, and so
  does a query that runs out of budget.

The sequence samples CF and OF with `setcc` *before* anything touches EFLAGS (the `lahf` shift
and the masks all write them), takes N and Z from one `lahf`, and ors each bit into its
architectural position: `Z` alone is `lahf; shl; and; mov` (4 instructions), `CZ` is 7, and the
full `NZCV` is 9 because one `lea` folds C and V into a single register before the shift. The
kill switch emits the pre-change ten-instruction sequence byte for byte. The pack still relies on
the low bits of `cl`/`dl` being clear apart from what `setcc` writes - the same assumption the
pre-change sequence made, since it shifts those whole registers - and the unit test
`every_pack_mask_writes_exactly_its_bits` makes it explicit by zeroing them in its prologue.

**Measured**, 31 interleaved in-process rounds per run, three independent runs per guest; the
table gives one representative `on`/`off` pair and the delta of each run (medians):

| guest | on | off | deltas of the three runs | packs (on) |
|---|---|---|---|---|
| 20 iterations | 2.30 ms | 2.27 ms | +0.2%, +2.1%, -1.8% (median **+0.2%**) | 3/108 partial |
| 100 iterations | 6.35 ms | 6.43 ms | -1.3%, -2.2%, +1.1% (median **-1.3%**) | 3/108 partial |
| 400 iterations | 21.41 ms | 21.70 ms | -1.5%, +0.1%, -1.8% (median **-1.5%**) | 3/108 partial |

Translation time moves by -0.5% to +0.5% (noise: the extra query per block is a memo hit) and
code bytes fall 0.18% (88,121 -> 87,961 in the chained configuration). The steady-state win is
small but consistent in sign (two of three runs at each of 100 and 400 iterations); the
20-iteration gate is dominated by the fixed translation cost and is pure noise at this size. The
honest reading: **the mask idea pays where the flags feed a branch chain, and CoreMark barely has
one** - 88% of its packs are full packs forced by a reachable return. The feature is a
three-to-ten-instruction saving per narrow pack, which is 4x on a `Z`-only site, and it is the
shape a `switch` or a short-circuit condition produces when each branch starts its own block;
`pack_masks.rs` is built around exactly that shape.

CLI medians on the same host with this change (9 runs, `target/debug/rox`): 4.99 ms (20
iterations, 1.12x qemu-aarch64's 5.57), 8.75 ms (100, 1.27x 11.10) and 24.08 ms (400, 1.35x
32.50); T0 is 181.3 ms and 883.6 ms. Run-to-run host variance moves these ratios by about
+-0.05x, so read them against the qemu number of the same session.

**The next step on the pack is not a mask.** A per-call-site caller-liveness byte (the call site
stores whether its own `pc + 4` continuation needs flags in the call frame's shadow-stack slot,
the `RET` tests it with `movzx` + `jrcxz` before the pack) would let a `RET` skip the 9-instruction
pack when *its* caller does not read flags, without the global bit that made
[`T1Config::caller_flags`] a measured loss. It costs two instructions at each paired call site
and two at the return instead of the pack, so it wins exactly where the call sites are mostly
dead - which is most of CoreMark.

> That estimate was too optimistic. The byte was implemented
> ([`T1Config::call_site_flags`]) and measured: 39% of the static packs go away and it still
> costs 1.6-2.4% at 400 iterations, because the hot call sites are not the dead ones and the
> bookkeeping is per call and per return. The next section has the design, the numbers and the
> reason the default is off.

### Caller-continuation liveness: sound, measured, off by default

The remaining exit-flag cost was the pack for a successor that ends in an unknown exit: 89 of
117 packs in the baseline corpus existed only because a flag-pass-through region ended in `RET`
and the analysis had to assume the unknown successor read the flags. `T1Config::caller_flags`
now threads caller information through the block map:

* every `BL` records a call edge from its target to `pc + 4`; direct branch/fallthrough edges and
the one-instruction T0 fallback edges (a refused block executes exactly one instruction under T0
and resumes at `pc + 4`) build the flow graph;
* a `RET` region walks backwards through that graph. The caller set is *trusted* only when every
backward root is a known call target, the return is `ret x30`, and no block in the region
clobbers the link register (a call link and an `SP`-relative restore are allowed); a `BR` target,
a program entry, `ret x9` or `add x30, x30, #8` keeps the old unconditional pack;
* a trusted return answers `CallerLive`: the exit emits a conditional pack that tests a mono-
tone one-byte caller-liveness bit in the call frame. The bit is set when a call site whose
continuation reads flags is translated. A late live caller therefore flips the bit and every
already-compiled conditional exit takes its pack path; a late dead caller changes nothing. No
block is re-materialised and no dispatcher code handle goes stale, which is why
`caller_flags_recompiles` is zero. The bit is checked without touching EFLAGS (`movzx` +
`jrcxz` over the fixed-size pack) because the flags being packed are still live.

Measured on CoreMark, 31 interleaved in-process rounds (same binary, only the switch flipped):

| guest | on | off | delta | packs (on/off) | conditional sites | code bytes (on/off) |
|---|---|---|---|---|---|---|
| 20 iterations | 5.369 ms | 5.130 ms | **+4.7%** (fastest +5.1%) | 70 / 108 | 38 | 89,266 / 88,958 |
| 100 iterations | 18.857 ms | 18.481 ms | **+2.0%** (fastest +2.6%) | 70 / 108 | 38 | 89,266 / 88,958 |
| 400 iterations | 70.045 ms | 69.394 ms | +0.9% (fastest +0.6%) | 70 / 108 | 38 | 89,266 / 88,958 |
| 100 iterations (unsound experiment) | 19.84 ms | 20.47 ms | -3.1% | 28 / 117 | none | n/a |

The sound version removes 38 packs but pays a two-instruction check at each of the 38 sites;
those sites are the hot ones (the packs left unconditional are mostly cold or behind untrusted
returns), so the check costs about as much as the packs it removes and never wins. The last row
is the deliberately unsound experiment that motivated the work: it removed 89 packs with no
check and measured -3.1%. The gap is exactly the control-flow information the sound analysis
cannot assume: `BLR` targets (CoreMark has one, calling the comparator functions), `BR` targets,
T0 fallback entries, tail calls into function entries, and modified link registers all keep the
conservative pack. The policy is therefore **off by default** and remains an opt-in knob; the
kill switch, counters and differential tests stay in the tree. The CoreMark CRCs are unchanged
with it on and the test suite runs every shape both ways.

### The per-call-site liveness byte: implemented, sound, measured, off by default

The pack profile said the next step was not a mask: 88% of the remaining packs were forced by a
reachable return that the caller-set analysis could not prove dead, and the global caller-liveness
bit was a loss because one bit for the whole program turns every optimistic exit into a pack.
[`T1Config::call_site_flags`] implements the per-call-site version. It is **off by default**: it
removes 39% of the static packs and still costs 1.6-2.4% at 400 iterations. This section is the
design, the soundness argument and the measurement that decided the default.

**The frame.** `CallFrame` gained two fields (`saved: [u8; CAPACITY]` and `ctx: u8`) and
`CODEGEN_VERSION` is 4. `ctx` is the *return context* of the function that is executing: "the
flags this function hands to its caller's continuation are needed". It starts at one, because a
function entered from the dispatcher returns through an unknown exit.

**What a call installs.** A paired `BL` looks at its own `pc + 4` continuation and installs its
[`CallKind`]:

| continuation | byte | why |
|---|---|---|
| reads the flags at entry | `1` | the callee must materialise what the continuation reads |
| writes them before reading | `0` | nothing below the call can observe the callee's flags |
| only passes them to its own caller | *no store* | the byte already holds the caller's context, which is what the continuation needs |

The call also saves the caller's byte in `saved[depth]`; the callee's `RET x30`, after it has
validated its link, restores it for the landing pad and gates its own pack on the installed byte.
Because `inherit` is a copy and `dead` is a zero store, **deadness propagates**: a call from a
dead continuation makes its callee dead, which makes everything it calls dead, all the way down.
An entry the analysis cannot name is conservative *at run time* instead: a `BLR` (it writes a new
link but pushes no shadow slot), a dispatcher entry, a mismatched link and the depth-limit slow
path all force the byte back to one. The in-function gates are two flag-clean instructions
(`movzx ecx, byte [rsi + CTX]; jrcxz`) in front of the pack; a site that also needs a mask
unconditionally gets two pack bodies, one per arm, because a pack consumes EFLAGS.

**The analysis.** A trusted return now answers `FlagNeed::dynamic`: "all four bits, but only when
the frame's byte is set". At a call edge the callee's dynamic obligations are resolved with the
same `CallKind` the call site installs: `live` makes them unconditional, `dead` drops them, and
`inherit` leaves them gated by the caller's context -- which is the byte, so the pack decisions at
the call's predecessors and the byte the call installs cannot disagree. Both sides read the kind
from one memoised query, `FlagAnalysis::continuation_call`. The global bit's contract is
untouched; with both switches on the per-site byte wins, because the two conditional forms must
not gate one pack.

**Measured**, 31 interleaved in-process rounds, three independent runs per guest:

| guest | on | off | deltas of the three runs |
|---|---|---|---|
| 20 iterations | 2.63-2.67 ms | 2.30-2.32 ms | +14.7%, +14.5%, +15.3% |
| 100 iterations | 6.76-6.84 ms | 6.27-6.35 ms | +8.6%, +7.8%, +6.5% |
| 400 iterations | 21.91-21.95 ms | 21.39-21.60 ms | +2.4%, +1.6%, +2.0% |

The corpus is 460 blocks in every run and both configurations execute the same 913/2,515/8,515
blocks, so the delta is the feature. Statically it does what it was supposed to: 70 paired call
sites, 19 of them `live`, 2 `inherit` and 49 `dead`, 108 static packs become 66 (39% fewer), and
25 exits became conditional gates. The cost is where the win is not:

* **Translation +25%** (1.19 -> 1.50 ms at 20 iterations, 1.37 -> 1.73 ms at 400). The per-site
  decision needs the caller-set walk (`trusted_return`, the predecessor and call-edge maps) that
  the global bit already paid for and that nothing built while the feature was off. That is +0.33
  ms per 460-block corpus, and it dominates the 20-iteration gate and still accounts for two
  thirds of the 400-iteration delta.
* **Execution +0.9%** at 400 iterations. The 42 packs removed are not the hot ones: CoreMark's
  hottest call sites (`core_state_transition`, 20k of the 36.5k dynamic calls) have continuations
  that loop back through another call, so they are `inherit` or `live`, and the packs inside the
  callee stay. The sites that do become dead are cold. Meanwhile every paired call pays three host
  instructions (save the byte, store the new one, and the link moves to r11 because the store uses
  AL) and every paired return pays two to restore it.

**Why the predicted 5-8% did not materialise.** The estimate assumed the packs hung off the
return; in this code generator they hang off the *producers*, and a producer's successor region
is dead only if the call that eventually consumes its values is dead. The measurement says that
is 39% of the sites and almost none of the executions. The sound design also cannot avoid the
per-call/per-return bookkeeping: the byte has to be saved and restored around every call, and
that is the same two-to-three instructions per call the gate saved. The unsound experiment in the
caller-flags section (remove 89 packs with *no* check, -3.1%) remains the ceiling for the whole
idea, and a sound version with two instructions of bookkeeping per site cannot reach it.

The switch stays in the tree with its tests, counters, kill switch and fingerprint because the
machinery is the general statement of the problem (a per-frame return context) and a workload
with more dead call sites -- or a dispatcher that keeps T1's translations alive across runs, where
the +25% translation is paid once -- could still gain. Run the A/B with
`cargo test -p rox-t1 --test coremark -- --ignored --nocapture bench_call_site_flags_ab`
(add `ROX_T1_BENCH_GUEST=$PWD/target/guests/coremark100` for steady state).
### What is still slow

> The per-family numbers in this section predate the flag-save work above. After it T1 is
> faster than qemu at 20, 100 and 400 iterations, so treat the qemu ratios below as history;
> the remaining template costs (B.cond, loads/stores, CBZ) are still the right map of what to
> attack next.

* **The remaining exit flag cost is the pack for a successor that ends in an unknown exit.**
  `T1Config::caller_flags` and `T1Config::call_site_flags` implement the sound caller-set
  versions (above); both are off by default because their conditional check costs about as much
  as the packs they remove on CoreMark. The per-site one is the closer miss (it removes 42
  packs with 25 gates and is only ~0.9% slower in execution; the translation cost is what makes
  it a loss), so the next attempt should attack the analysis cost (`trusted_return` is re-walked
  per query and the predecessor maps are rebuilt per summary), not the codegen.
  The unsound experiment still bounds the prize: 89 packs, -3.1% on the 100-iteration guest.
  Getting that without a per-site check needs a static optimistic compile plus invalidation of
  already-published code, which the current dispatcher contract (cached `TranslatedBlock`
  handles outside T1) cannot express safely; `FlagsPolicy::AbiFlags` remains the ABI-level
  escape hatch for compiler-generated code.
* **The direct form fires only where the tuple is authoritative.** gcc emits the compare in the
  same block as the branch, so on CoreMark only 4 of the 184 `B.cond` sites (17k of 843k
  executions) start parked; the rest decide from EFLAGS and pack for their successors. The shape
  it does fix - a run of one-instruction branch blocks - is what a `switch` or a short-circuit
  condition lowers to when the branches start their own blocks, so other workloads should gain
  more than this one. A producer in the same block would need the tuple written by the producer
  (`cmp` writing `nzcv` directly) and the condition read back from it, which trades an
  eleven-instruction pack for a four-instruction store plus the same two-instruction test.

* **Translation is `2.0-2.1 ms of the 6.5 ms in-process gate** for 449 translated blocks
  (`4.7 us each), against `4.4 ms of actual translated-code execution. The decoded-block cache
  removed the duplicate decode: the same run now performs 583 decodes instead of 952, and 369
  compile lookups are served from a decode that a flag summary already performed. On 9-run
  medians the profile translates in 2.08 ms with the cache and 2.12 ms without (`2%), a
  compile-only A/B over the same 449-block corpus is 1.1% faster, and the in-process gate is
  neutral (6.20 ms either way). Translation is
  no longer decode-bound: template emission, block publication and the code-cache bump
  allocator dominate it now. The latest chained profile translates 426 blocks in 2.36 ms
  (2.45 ms before the minimal bitfield/addressing/compare work), so that split is unchanged.
* **Steady state is about 1.4x qemu** (re-measured after the register-map work: 25.97 ms vs
  35.78 ms per 400 iterations, both well under T0's budget). The remaining gap is per-guest-instruction density: `5 host instructions per guest
  instruction against TCG's `2.5-3, because x5..x18 and x21..x30 still live in `CpuState` and
  each use costs a `mov` from or to `[rdi+off]`. Two static homes now do move this (x19/x20,
  -2.27% dynamic host instructions and -3.2% wall at 400), but a block-local value cache (the
  section above: -0.14% dynamic instructions, neutral wall time) does not, and a third home is
  a measured loss because it would take `r10` from the `lahf` save. The
  template-shape work documented above removed the pure-copy and unshifted in-place
  redundancies (moves are 1.67 host instructions per execution instead of 2.71, in-place ALUs
  no longer copy their second operand, and an unchained block only saves and spills the homes
  it touches), but a real register allocator (T2) that can keep a value live *across* blocks is
  still the structural answer. After this work the remaining dynamic body instructions are
  dominated by the exit paths: `B.cond` 12.55M at 14.89 each (the flag round trip, 47% of every
  host instruction the corpus executes), `CBZ/CBNZ` 4.00M at 10.06, `B` 0.20M at 3.99, `RET`
  0.18M at 5.00, `BL` 0.18M at 6.03, `TBZ/TBNZ` 0.10M at 11.96 and `BLR` 45k at 7.00. The
  template families are then loads/stores 2.55M at 1.92 (an unmapped base or a store source is
  a load that cannot fold into the operand), logical (shifted) 1.79M at 2.36, bitfield 1.12M at
  3.01 (mostly the shift/mask shapes that still need the `pushfq` / `popfq` pair), ADD/SUB
  immediate 1.07M at 1.20, logical immediate 0.66M at 1.87, `MADD/MSUB` 0.63M at 3.34 and
  `CCMP/CCMN` 121k at 11.00. A BMI2 shift (`shrx` / `sarx`) would make the remaining bitfield
  shifts flag-clean and save one instruction at flag-live sites, `MADD` could drop one
  instruction for an accumulate-in-place destination, and neither is as valuable as the exit
  flag path.
* **An in-place 32-bit ALU op on an unmapped register** is still load + 32-bit op + 8-byte
  store. The 32-bit host op is what clears the guest upper half, so the store cannot be a
  32-bit memory form and the load cannot be skipped; the unshifted case now folds the second
  operand into the op (three instructions, not four), which is the floor without a home.
* **The 1,535 T0 fallback steps** (one NEON-heavy function at `0x401d80` plus a `UDIV`) are
  unchanged and now a noticeable fraction of the remaining time; vector load/store pairs and a
  small integer SIMD subset would remove almost all of them.
* Dispatcher traffic is no longer the bottleneck. Direct `BL`/`RET x30` pairing cut executed
  block calls 43,523 -> 13,795, and shadow-map dispatch (docs/design/01 section 5.2) cut them
  to 545: the 6,492 block calls that started at `0x400c44` (the instruction after `blr x25` in
  `core_list_mergesort`), the 4,263 at `cmp_idx` and the 2,229 at `cmp_complex` are all probe
  hits now. Neither mechanism moved wall-clock time much (about 2% and 0.4%), because a
  dispatcher trip was already a few tens of nanoseconds. What is left is the translated code
  itself and the 1,538 T0 steps below.
* The remaining 1,538 fallback steps are not the scalar Div/MulHigh/Count gap this note used to
  predict. They are one function at `0x401d80` (called 80 times) whose entry block contains a
  NEON `MOVI` and 128-bit vector `LDP`/`STP`, so T1 refuses the whole block and T0 runs it.
  A separate `UDIV` at `0x402404` accounts for 27 steps. Vector load/store pairs and the
  small integer SIMD subset would remove almost all of them; scalar coverage would not.


### Latest CLI re-measurement (shared home sequences)

The same harness as the benchmark note, 9-run medians on the current host, after the shared
home sequences: T1 5.27 / 9.53 / 26.13 ms for the 20 / 100 / 400-iteration guests against
qemu-aarch64 6.42 / 12.74 / 36.18 ms (1.22x / 1.34x / 1.38x) and T0 201.8 / 985.5 ms (the
400-iteration guest is past T0's step budget). The absolute qemu numbers move between host
runs, so compare the ratios with the earlier note rather than the raw milliseconds. A fresh
rox aot image of the 400-iteration guest loads 460 blocks with translated: 0 and replays in
24.29 ms versus 26.13 ms for on-demand translation, and its integrity/fingerprint checks still
reject a stale image (that one falls back to 434 translated blocks and the same CRCs).
