# LTP syscall subset for rox

`tools/ltp.sh` is the bounded real-LTP harness. It pins LTP **20250930**
(`048fa4d69ddbe8a94aa15da9bdc85713ab07a0abbc3de2b8bdd9757644aef1e4`) and downloads the
release tarball into `target/ltp/`, which is gitignored. Nothing from the LTP tree is
committed.

The subset is deliberately bounded and tracks the linux-user surface rox claims:

```
getpid/getpid02    getuid/getuid01   getgid/getgid01   openat/openat01
read/read01        write/write01     chdir/chdir04     fchdir/fchdir01
fchdir/fchdir02    getcwd/getcwd02   getcwd/getcwd03   symlink/symlink02
symlink/symlink04  symlinkat/symlinkat01               readlinkat/readlinkat01
readlinkat/readlinkat02             dup2/dup201       dup3/dup3_01
dup3/dup3_02       pipe/pipe01       mmap/mmap01       msync/msync01
msync/msync02      msync/msync03     clone/clone01     futex/futex_wait01
epoll_wait/epoll_wait03             socketpair/socketpair01   uname/uname01
```

Every binary is built static for aarch64 with `aarch64-linux-gnu-gcc` and LTP's
`libltp.a`, then run under `qemu-aarch64`, rox T0 and rox T1. Output is parsed from
LTP's TAP lines (`TPASS`/`TFAIL`/`TBROK`/`TCONF`) rather than the summary counters:
the T1 host-fork bridge leaves `MAP_SHARED` pages private, so those counters cannot be
trusted there. qemu and T0 pass all 28 runnable tests (getgid01 is root-only); T1 passes 25
and the remaining rows are host-fork-bridge limits. The full table is in `docs/STATUS.md`.

## Compatibility patches

`patches/` contains two build-time adaptations applied only to the downloaded tree:

- `0001-meminfo-missing.patch`: `tst_available_mem()` and `tst_available_swap()`
  return 0 instead of aborting when rox's minimal `/proc` has no `meminfo`.
- `0002-tmpdir-chown-enosys.patch`: LTP's temporary-directory ownership reset tolerates
  `chown(2)` returning ENOSYS.

Neither patch changes a syscall under test. `chdir(2)`/`fchdir(2)` are implemented, so LTP's
temporary-directory setup now works on T0 and T1. Root-only tests (`readlink01`, `symlink03`,
`readlink03`, `chdir01`, `fchdir03`) are not selected because the harness runs as uid 1000;
`getcwd01` is excluded because qemu-aarch64 itself fails it on this host.

## Rate fixture

`syscall_rate.c` is a self-contained static guest that measures guest syscall entries/s
for `getpid`, a pipe ping-pong, `openat`+`close` and `mmap`+`munmap`. The harness runs it
after the LTP table and writes `target/ltp/rate.tsv`.

## Bounds

- per LTP binary: 20 s (`ROX_LTP_TIMEOUT`)
- per rate binary: 20 s (`ROX_LTP_RATE_TIMEOUT`)
- download: 240 s
- warm tree: about a minute; `--rebuild` re-extracts and re-configures
