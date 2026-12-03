# CoreMark (vendored)

The EEMBC CoreMark sources here come from https://github.com/eembc/coremark and are
Apache-2.0 licensed (see LICENSE.md). Only the five benchmark translation units and the header
are vendored; the upstream build system is not.

`benchmarks/coremark/port/` is rox's freestanding aarch64 Linux port: raw syscalls, a small
printf that covers CoreMark's formats, a millisecond clock, and a _start that calls main.

Build and (optionally) compare the CRC report against qemu:

```sh
cargo run -p xtask -- coremark --iterations 200 --run
```

The timing numbers are host-dependent, so the comparison is on the seed and CRC lines, not the
whole output.
