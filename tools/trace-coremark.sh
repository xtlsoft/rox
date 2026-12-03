#!/usr/bin/env bash
# Build a deterministic CoreMark image (fixed SP, clock returns 0) and find the first
# instruction where T0's state diverges from qemu-aarch64's per-instruction CPU trace.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
cat > target/coremark_fixed.S <<'EOF'
    .text
    .global _start
_start:
    adrp    x0, rox_stack_top
    add     x0, x0, :lo12:rox_stack_top
    mov     sp, x0
    mov     x0, #1
    mov     x1, #0
    mov     x2, #0
    msr     nzcv, xzr
    bl      main
    mov     x8, #93
    svc     #0
    .bss
    .align  12
    .space  65536
rox_stack_top:
EOF
CF="-static -nostdlib -fno-builtin -fno-stack-protector -Ibenchmarks/coremark -Ibenchmarks/coremark/port -DITERATIONS=1 -DTOTAL_DATA_SIZE=2000 -DROX_NO_CLOCK=1"
aarch64-linux-gnu-gcc -O1 $CF -o target/guests/coremark_fixed \
  benchmarks/coremark/core_list_join.c benchmarks/coremark/core_main.c \
  benchmarks/coremark/core_matrix.c benchmarks/coremark/core_state.c \
  benchmarks/coremark/core_util.c benchmarks/coremark/port/core_portme.c \
  benchmarks/coremark/port/ee_printf.c target/coremark_fixed.S
ROX_TRACE_ELF="$root/target/guests/coremark_fixed" \
  cargo test -p rox-linux-user --test trace_diff -- --ignored --nocapture
