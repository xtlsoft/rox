//! Differential test for the SVE integer subset.
//!
//! One freestanding guest exercises the instructions the decoder and T0 implement: a WHILELT
//! tail-masked add loop, PTRUE patterns, WHILELT/WHILELE/WHILELS, SETFFR/RDFFR/WRFFR, PTEST
//! flags, CNT, MOVPRFX plus a destructive ADD, DUP, ADD/SUB immediate and a widening LD1B.
//! It writes three dumps (160, 96 and 328 bytes) and is run under qemu-aarch64 at a 256-bit
//! vector length and under T0; stdout and exit status must match byte for byte.

use std::path::{Path, PathBuf};

use rox_a64::Persona;
use rox_difftest::runner::{self, Toolchain};
use rox_interp::Trap;
use rox_mem::Memory;

/// Run an ELF in-process at an explicit SVE vector length.
///
/// `rox-linux-user` still owns the prctl surface (see docs/SVE.md section 6), so the
/// differential harness loads the image itself, selects the VL through the new
/// `CpuState::set_vl_bits` entry point, and services the tiny syscall set these freestanding
/// guests use: `write`, `exit` and the `PR_SVE_SET_VL`/`PR_SVE_GET_VL` calls that let the
/// guest mirror qemu's `sve-default-vector-length` selection. This keeps the gate on the real
/// T0 executor without editing linux-user in this wave.
fn run_rox_at_vl(elf: &Path, vl_bits: u32) -> Result<runner::ExecOutput, String> {
    let bytes = std::fs::read(elf).map_err(|error| format!("read {}: {error}", elf.display()))?;
    let argv = [elf.to_string_lossy().into_owned()];
    let mut image = rox_linux_user::load_elf(&bytes, &argv, &[])
        .map_err(|error| format!("load {}: {error}", elf.display()))?;
    image
        .state
        .set_vl_bits(vl_bits)
        .map_err(|error| format!("VL {vl_bits}: {error}"))?;
    let persona = Persona::baseline();
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    for _ in 0..10_000_000u64 {
        match rox_interp::step_with(&mut image.state, &mut image.mem, &persona) {
            Ok(()) => {}
            Err(Trap::Syscall { pc, nr }) => {
                image.state.pc = pc.wrapping_add(4);
                match nr {
                    64 => {
                        let fd = image.state.x[0];
                        let address = image.state.x[1];
                        let len = image.state.x[2] as usize;
                        let mut buffer = vec![0u8; len];
                        image
                            .mem
                            .read(address, &mut buffer)
                            .map_err(|error| format!("read syscall buffer: {error:?}"))?;
                        match fd {
                            1 => stdout.extend_from_slice(&buffer),
                            2 => stderr.extend_from_slice(&buffer),
                            _ => {}
                        }
                        image.state.x[0] = len as u64;
                    }
                    93 => {
                        return Ok(runner::ExecOutput {
                            stdout,
                            stderr,
                            exit: (image.state.x[0] & 0xff) as i32,
                            note: None,
                        });
                    }
                    167 => {
                        // prctl(PR_SVE_SET_VL/GET_VL): report the VL the harness selected.
                        let option = image.state.x[0];
                        image.state.x[0] = match option {
                            50 | 51 => u64::from(image.state.vl_bytes()),
                            _ => u64::MAX,
                        };
                    }
                    other => return Err(format!("unsupported guest syscall {other}")),
                }
            }
            Err(trap) => {
                return Err(format!(
                    "trap at pc {:#x} at VL {vl_bits}: {trap:?}",
                    image.state.pc
                ));
            }
        }
    }
    Err(format!("guest exceeded the step budget at VL {vl_bits}"))
}

/// Total stdout the guest produces: the 160-byte result vector, 96 bytes of predicate-pattern
/// stores and 328 bytes of predicate/FFR/CNT/MOVPRFX/load dumps.
const DUMP_BYTES: usize = 584;

const GUEST: &str = r#".text
.global _start
_start:
  mov x6, #40
  mov x9, #0
  adr x1, a
  adr x2, b
1:
  mov w10, #3
  mul w11, w9, w10
  add w11, w11, #1
  str w11, [x1, x9, lsl #2]
  mov w12, #2
  mul w13, w9, w12
  mov w14, #100
  sub w11, w14, w13
  str w11, [x2, x9, lsl #2]
  add x9, x9, #1
  cmp x9, x6
  b.lo 1b

  adr x4, c
  mov x0, #0
2:
  whilelt p0.s, x0, x6
  ptest p0, p0.b
  b.eq 3f
  ld1w {z0.s}, p0/z, [x1, x0, lsl #2]
  ld1w {z1.s}, p0/z, [x2, x0, lsl #2]
  add z0.s, p0/m, z0.s, z1.s
  st1w {z0.s}, p0, [x4, x0, lsl #2]
  incw x0
  b 2b
3:
  mov x0, #1
  adr x1, c
  mov x2, #160
  mov x8, #64
  svc #0

  adr x5, out
  mov w1, #255
  dup z0.b, w1
  ptrue p1.b, all
  st1b {z0.b}, p1, [x5]
  ptrue p2.s, vl4
  st1b {z0.b}, p2, [x5, #1, mul vl]
  ptrue p3.d, vl2
  st1b {z0.b}, p3, [x5, #2, mul vl]

  mov x0, #1
  adr x1, out
  mov x2, #96
  mov x8, #64
  svc #0

  adr x5, out2
  mov x0, #2
  mov x1, #9
  whilelt p1.s, x0, x1
  st1b {z0.b}, p1, [x5]
  add x5, x5, #32

  mov x2, #-1
  mov x3, #1
  whilele p2.d, x2, x3
  st1b {z0.b}, p2, [x5]
  add x5, x5, #32

  mov x4, #-1
  mov x5, #-1
  whilels p3.h, x4, x5
  adr x5, out2
  add x5, x5, #64
  st1b {z0.b}, p3, [x5]
  add x5, x5, #32

  setffr
  rdffr p4.b
  st1b {z0.b}, p4, [x5]
  add x5, x5, #32

  wrffr p3.b
  rdffr p5.b
  st1b {z0.b}, p5, [x5]
  add x5, x5, #32

  rdffr p6.b, p2/z
  st1b {z0.b}, p6, [x5]
  add x5, x5, #32

  ptest p1, p2.b
  cset w6, eq
  cset w7, cs
  cset w8, mi
  cset w9, vs
  strb w6, [x5]
  strb w7, [x5, #1]
  strb w8, [x5, #2]
  strb w9, [x5, #3]
  add x5, x5, #8

  mov w10, #15
  dup z1.s, w10
  cnt z2.s, p1/m, z1.s
  st1w {z2.s}, p1, [x5]
  add x5, x5, #32

  mov w11, #2
  dup z3.s, w10
  dup z4.s, w11
  movprfx z5.s, p1/z, z3.s
  add z5.s, p1/m, z5.s, z4.s
  st1w {z5.s}, p1, [x5]
  add x5, x5, #32

  dup z6.b, w10
  add z6.b, z6.b, #1
  sub z6.b, z6.b, #2
  ptrue p7.b, all
  st1b {z6.b}, p7, [x5]
  add x5, x5, #32

  adr x12, bytes
  ld1b {z7.d}, p7/z, [x12]
  st1d {z7.d}, p7, [x5]

  mov x0, #1
  adr x1, out2
  mov x2, #328
  mov x8, #64
  svc #0

  mov x0, #0
  mov x8, #93
  svc #0

.data
.align 4
a:
  .skip 256
b:
  .skip 256
c:
  .skip 256
out:
  .skip 96
out2:
  .skip 384
bytes:
  .byte 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88
"#;

/// A compiler-generated guest: `sve_add` is a plain C loop that gcc auto-vectorises at
/// `-O3 -march=armv8-a+sve` into `cntw`/`whilelo`/`ld1w`/unpredicated `add`/`st1w`.
/// The fill loops are kept scalar so the fixture does not depend on gcc's wider SVE idiom
/// selection. `mark` gives the RW segment non-zero file content, which the current ELF loader
/// needs (a purely bss RW segment has a file offset past EOF and is rejected as truncated).
const C_GUEST: &str = r#"typedef unsigned long u64;

static long sys3(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}

int mark = 7;

__attribute__((optimize("no-tree-vectorize")))
static void fill(int *p, int n, int k) {
    for (int i = 0; i < n; i++) p[i] = i * k + mark;
}

void sve_add(int *restrict c, const int *restrict a, const int *restrict b, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] + b[i];
}

static int A[64];
static int B[64];
static int C[64];

void _start(void) {
    fill(A, 40, 3);
    fill(B, 40, -2);
    sve_add(C, A, B, 40);
    sys3(64, 1, (long)C, 160);
    sys3(93, 0, 0, 0);
    for (;;) { }
}
"#;

/// Compiler-generated SVE2 guest: a plain C max-then-multiply loop compiled at
/// `-O3 -march=armv8-a+sve2` vectorises to `smax`, `mul`, `whilelo`, `ld1w` and `st1w`.
const C_GUEST_SVE2: &str = r#"typedef unsigned long u64;

static long sys3(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}

int mark = 7;

__attribute__((optimize("no-tree-vectorize")))
static void fill(int *p, int n, int k) {
    for (int i = 0; i < n; i++) p[i] = i * k + mark;
}

void sve2_maxmul(int *restrict c, const int *restrict a, const int *restrict b, int n) {
    for (int i = 0; i < n; i++) {
        int hi = a[i] > b[i] ? a[i] : b[i];
        c[i] = hi * b[i];
    }
}

static int A[64];
static int B[64];
static int C[64];

void _start(void) {
    fill(A, 40, 3);
    fill(B, 40, -2);
    sve2_maxmul(C, A, B, 40);
    sys3(64, 1, (long)C, 160);
    sys3(93, 0, 0, 0);
    for (;;) { }
}
"#;

/// Compiler-generated SVE floating-point guest: a plain C multiply-add loop compiled at
/// `-O3 -march=armv8-a+sve`, which gcc vectorises to `fmov z2.s, #1.5` (FDUP), `ld1w`,
/// predicated `fmul` and `fadd`, and `st1w` over a `whilelo` tail. The scalar fill loop
/// uses a small constant table so the fixture does not pull in AdvSIMD conversions T0 has not
/// implemented yet.
const C_GUEST_FP: &str = r#"typedef unsigned long u64;

static long sys3(long nr, long a, long b, long c) {
    register long x8 __asm__("x8") = nr;
    register long x0 __asm__("x0") = a;
    register long x1 __asm__("x1") = b;
    register long x2 __asm__("x2") = c;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}

static const float SEED[8] = { 1.0f, 2.5f, -3.25f, 0.5f, 7.5f, -0.125f, 100.5f, -42.0f };

__attribute__((optimize("no-tree-vectorize")))
static void fill(float *p, int n, float k) {
    for (int i = 0; i < n; i++) p[i] = SEED[i & 7] * k;
}

void sve_fp(float *restrict c, const float *restrict a, const float *restrict b, int n) {
    for (int i = 0; i < n; i++) c[i] = a[i] * b[i] + 1.5f;
}

static float A[64];
static float B[64];
static float C[64];

void _start(void) {
    fill(A, 40, 3.25f);
    fill(B, 40, -2.5f);
    sve_fp(C, A, B, 40);
    sys3(64, 1, (long)C, 160);
    sys3(93, 0, 0, 0);
    for (;;) { }
}
"#;

/// Hand-encoded `INDEX` and vector `INC/DEC` guest: each vector's byte-lane view is stored
/// so the whole predicate/byte layout is compared at once.
const INDEX_GUEST: &str = r#".text
.global _start
_start:
  adr x5, out
  ptrue p7.b, all

  index z0.b, #5, #-3
  st1b {z0.b}, p7, [x5]

  mov w1, #-1
  mov w2, #2
  index z1.b, w1, w2
  st1b {z1.b}, p7, [x5, #1, mul vl]

  mov w3, #7
  index z2.h, w3, #-2
  st1h {z2.h}, p7, [x5, #2, mul vl]

  mov w4, #-2
  index z3.s, #3, w4
  st1w {z3.s}, p7, [x5, #3, mul vl]

  index z4.d, #0, #1
  st1d {z4.d}, p7, [x5, #4, mul vl]

  index z5.d, #15, #1
  incd z5.d, all, mul #2
  st1d {z5.d}, p7, [x5, #5, mul vl]

  index z6.s, #0, #10
  decw z6.s, pow2
  st1w {z6.s}, p7, [x5, #6, mul vl]

  index z7.h, #0, #1
  inch z7.h, pow2, mul #3
  st1h {z7.h}, p7, [x5, #7, mul vl]

  mov x0, #1
  adr x1, out
  mov x2, #256
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
out:
  .skip 256
"#;

/// A VL-agnostic guest: every dump block stores `cntb` bytes, so the same instructions produce
/// a 48-byte header plus `blocks * VL` bytes of output at every vector length. It exercises the
/// families whose lane counts were hard-wired before this wave: predicate patterns, WHILE*,
/// PTEST flags, FFR, CNT/INC/DEC, INDEX, ADD/SUB immediate, SEL/MOVPRFX, LD1/ST1 with MUL VL,
/// TBL and the SVE2 SMAX/MUL pair. The guest asks the kernel for the vector length it is already
/// running at through `prctl(PR_SVE_SET_VL, cntb)`, which is a no-op for qemu's
/// `sve-default-vector-length` and is serviced by the harness for rox.
const MULTIVL_GUEST: &str = r#".text
.global _start
_start:
  cntb x20
  mov x0, #50
  mov x1, x20
  mov x2, #0
  mov x3, #0
  mov x4, #0
  mov x8, #167
  svc #0
  cntb x20
  cntw x21
  cntd x22
  adr x5, out
  str x20, [x5]
  str x21, [x5, #8]
  str x22, [x5, #16]
  mov x0, #5
  incw x0, all, mul #2
  str x0, [x5, #24]
  add x19, x5, #48

  adr x1, a
  adr x2, b
  mov x9, #0
1:
  cmp x9, x21
  b.hs 2f
  mov w10, #3
  mul w11, w9, w10
  add w11, w11, #1
  str w11, [x1, x9, lsl #2]
  mov w12, #2
  mul w13, w9, w12
  mov w14, #100
  sub w11, w14, w13
  str w11, [x2, x9, lsl #2]
  add x9, x9, #1
  b 1b
2:
  adr x3, c
  mov x0, #0
3:
  whilelt p0.s, x0, x21
  ptest p0, p0.b
  b.eq 4f
  ld1w {z0.s}, p0/z, [x1, x0, lsl #2]
  ld1w {z1.s}, p0/z, [x2, x0, lsl #2]
  add z0.s, p0/m, z0.s, z1.s
  st1w {z0.s}, p0, [x3, x0, lsl #2]
  incw x0
  b 3b
4:
  ptrue p7.b, all
  adr x4, c
  ld1w {z0.s}, p7/z, [x4]
  st1b {z0.b}, p7, [x19]
  add x19, x19, x20

  mov w0, #255
  dup z30.b, w0
  mov w0, #0
  dup z31.b, w0

  ptrue p1.s, vl4
  sel z1.b, p1, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  ptrue p2.h, pow2
  sel z1.b, p2, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  ptrue p3.b, vl7
  sel z1.b, p3, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  mov x0, #2
  sub x1, x20, #1
  whilelt p4.b, x0, x1
  sel z1.b, p4, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  mov x2, #-1
  mov x3, #1
  whilele p5.d, x2, x3
  sel z1.b, p5, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  ptest p1, p2.b
  cset w6, eq
  cset w7, cs
  cset w8, mi
  cset w9, vs
  strb w6, [x5, #32]
  strb w7, [x5, #33]
  strb w8, [x5, #34]
  strb w9, [x5, #35]

  setffr
  rdffr p6.b
  sel z1.b, p6, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  wrffr p3.b
  rdffr p6.b
  sel z1.b, p6, z30.b, z31.b
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  index z1.b, #0, #1
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  index z1.h, #-3, #2
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  mov w0, #-2
  index z1.s, #3, w0
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  index z1.d, #15, #1
  incd z1.d, all, mul #3
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  index z1.s, #0, #10
  decw z1.s, pow2, mul #2
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  index z1.h, #0, #1
  inch z1.h, pow2, mul #3
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  mov w0, #10
  dup z1.b, w0
  add z1.b, z1.b, #1
  sub z1.b, z1.b, #2
  st1b {z1.b}, p7, [x19]
  add x19, x19, x20

  adr x4, a
  ld1w {z2.s}, p7/z, [x4]
  adr x4, b
  ld1w {z3.s}, p7/z, [x4]
  mov w0, #255
  dup z4.b, w0
  sel z5.s, p1, z2.s, z4.s
  st1b {z5.b}, p7, [x19]
  add x19, x19, x20

  movprfx z6.s, p1/z, z2.s
  add z6.s, p1/m, z6.s, z3.s
  st1b {z6.b}, p7, [x19]
  add x19, x19, x20

  index z7.b, #0, #1
  tbl z8.b, {z7.b}, z7.b
  st1b {z8.b}, p7, [x19]
  add x19, x19, x20

  ptrue p1.s, vl4
  smax z2.s, p1/m, z2.s, z3.s
  st1b {z2.b}, p7, [x19]
  add x19, x19, x20
  mul z2.s, p1/m, z2.s, z3.s
  st1b {z2.b}, p7, [x19]
  add x19, x19, x20

  mov x0, #1
  adr x1, out
  mov x2, #__BLOCKS__
  mul x2, x20, x2
  add x2, x2, #48
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0

.data
.align 4
a:
  .skip 1024
b:
  .skip 1024
c:
  .skip 1024
out:
  .skip 8192
"#;

/// Build the VL-agnostic guest and return it with its dump-block count.
fn multivl_guest() -> (String, usize) {
    let blocks = MULTIVL_GUEST.matches("add x19, x19, x20").count();
    let source = MULTIVL_GUEST.replace("__BLOCKS__", &blocks.to_string());
    (source, blocks)
}

/// Hosted guest that calls the real glibc `memcpy`/`memmove` on a 1 MiB buffer with SVE
/// advertised. qemu 8.2's `-cpu max` advertises MOPS, so glibc resolves `memcpy` to its MOPS
/// implementation there; rox's SVE persona does not advertise MOPS, so glibc resolves to
/// `__memcpy_sve`. Both must copy identically.
const SVE2_IFUNC_GUEST: &str = r#"#define _GNU_SOURCE
#include <stdio.h>
#include <stdint.h>
#include <sys/auxv.h>

static int selected;

static uint64_t finalize(const uint64_t *values) {
    uint64_t sum = 0;
    for (int i = 0; i < 8; i++) {
        sum = sum * 131 + values[i];
    }
    return sum;
}

static uint64_t base_kernel(uint64_t seed) {
    uint64_t values[8];
    for (int i = 0; i < 8; i++) {
        int64_t value = (int64_t)(seed + (uint64_t)i * 1000003u);
        values[i] = (uint64_t)((value + 4) >> 3);
    }
    return finalize(values);
}

static uint64_t sve2_kernel(uint64_t seed) {
    uint64_t values[8];
    for (int i = 0; i < 8; i++) {
        values[i] = seed + (uint64_t)i * 1000003u;
    }
    uint64_t *p = values;
    __asm__ volatile(
        "ptrue p0.d, all\n\t"
        "ld1d {z0.d}, p0/z, [%0]\n\t"
        "srshr z0.d, p0/m, z0.d, #3\n\t"
        "st1d {z0.d}, p0, [%0]\n\t"
        : "+r"(p)
        :
        : "z0", "p0", "memory");
    return finalize(values);
}

static void *resolve(void) {
    unsigned long hwcap2 = getauxval(AT_HWCAP2);
    selected = !!(hwcap2 & (1UL << 1));
    return selected ? sve2_kernel : base_kernel;
}

uint64_t work(uint64_t seed) __attribute__((ifunc("resolve")));

int main(void) {
    uint64_t result = work(0x1234567800000000ull);
    printf("ifunc=%d result=%016llx\n", selected, (unsigned long long)result);
    return 0;
}
"#;

const MEMCPY_GUEST: &str = r#"#include <string.h>
#include <unistd.h>
#include <stdint.h>

static unsigned char src[1 << 20];
static unsigned char dst[1 << 20];

static uint64_t hash(const void *p, size_t n) {
    const unsigned char *b = p;
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

int main(void) {
    for (size_t i = 0; i < sizeof src; i++)
        src[i] = (unsigned char)(i * 131 + (i >> 8) + 7);
    memset(dst, 0xa5, sizeof dst);
    volatile size_t n = sizeof src;
    memcpy(dst, src, n);
    uint64_t h1 = hash(dst, sizeof dst);
    memmove(dst + 4096, dst, 1 << 19);
    uint64_t h2 = hash(dst, sizeof dst);
    uint64_t out[2] = { h1, h2 };
    write(1, out, sizeof out);
    return 0;
}
"#;

/// Number of dump blocks in the generated SVE2 guest.
///
/// Each block stores the current vector length worth of bytes and advances the output pointer by
/// cntb (X20), so the expected output length is blocks * VL + 8 bytes for the trailing FPSR
/// word. The generator counts its own blocks, so the expected length cannot drift away from the
/// guest it belongs to.
fn sve2_dump_blocks(src: &str) -> usize {
    src.matches("add x12, x12, x20").count()
}

/// Expected stdout size of the SVE2 guest at a vector length in bits.
fn sve2_dump_bytes(src: &str, vl_bits: u32) -> usize {
    sve2_dump_blocks(src) * (vl_bits as usize / 8) + 8
}

/// Source values covering both signed boundaries and unsigned saturation for every width.
const SVE2_A_B: &[u64] = &[
    0x7f, 0x80, 0xff, 0x00, 0x40, 0xc0, 0x55, 0xaa, 0x10, 0xfe, 0x02, 0x81, 0x7e, 0x33, 0xcc, 0x01,
    0x7f, 0x80, 0xff, 0x00, 0x40, 0xc0, 0x55, 0xaa, 0x10, 0xfe, 0x02, 0x81, 0x7e, 0x33, 0xcc, 0x01,
];
const SVE2_B_B: &[u64] = &[
    0x01, 0xff, 0x01, 0x7f, 0x40, 0x41, 0xaa, 0x55, 0x80, 0x01, 0x7f, 0x7f, 0x81, 0xcc, 0x33, 0xff,
    0x01, 0xff, 0x01, 0x7f, 0x40, 0x41, 0xaa, 0x55, 0x80, 0x01, 0x7f, 0x7f, 0x81, 0xcc, 0x33, 0xff,
];
const SVE2_A_H: &[u64] = &[
    0x7fff, 0x8000, 0xffff, 0x0000, 0x4000, 0xc000, 0x5555, 0xaaaa, 0x1234, 0xfffe, 0x0002, 0x8001,
    0x7ffe, 0x3333, 0xcccc, 0x0001,
];
const SVE2_B_H: &[u64] = &[
    0x0001, 0xffff, 0x0001, 0x7fff, 0x4000, 0x4001, 0xaaaa, 0x5555, 0x8000, 0x0001, 0x7fff, 0x7fff,
    0x8001, 0xcccc, 0x3333, 0xffff,
];
const SVE2_A_S: &[u64] = &[
    0x7fff_ffff,
    0x8000_0000,
    0xffff_ffff,
    0,
    0x4000_0000,
    0xc000_0000,
    0x5555_5555,
    0xaaaa_aaaa,
];
const SVE2_B_S: &[u64] = &[
    1,
    0xffff_ffff,
    1,
    0x7fff_ffff,
    0x4000_0000,
    0x4000_0001,
    0xaaaa_aaaa,
    0x5555_5555,
];
const SVE2_A_D: &[u64] = &[
    0x7fff_ffff_ffff_ffff,
    0x8000_0000_0000_0000,
    0xffff_ffff_ffff_ffff,
    0,
];
const SVE2_B_D: &[u64] = &[1, 0xffff_ffff_ffff_ffff, 1, 0x7fff_ffff_ffff_ffff];

/// Table indices for TBL: in-range entries for a single table, more for two tables, and
/// deliberately out-of-range values (which must produce zero).
const SVE2_IDX_B: &[u64] = &[
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40,
    41, 42, 43, 44, 45, 46,
];
const SVE2_IDX_H: &[u64] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 18, 19];
const SVE2_IDX_S: &[u64] = &[0, 1, 6, 7, 8, 9, 15, 16];
const SVE2_IDX_D: &[u64] = &[0, 1, 4, 7];

/// Shift amounts for the register-shift forms: zero, ordinary, esize-1, esize and larger.
const SVE2_SH_B: &[u64] = &[
    0, 1, 2, 7, 8, 9, 16, 31, 0, 1, 2, 7, 8, 9, 16, 31, 0, 1, 2, 7, 8, 9, 16, 31, 0, 1, 2, 7, 8, 9,
    16, 31,
];
const SVE2_SH_H: &[u64] = &[
    0, 1, 2, 15, 16, 17, 32, 0xffff, 0, 1, 2, 15, 16, 17, 32, 0xffff,
];
const SVE2_SH_S: &[u64] = &[0, 1, 31, 32, 33, 64, 0xffff_ffff, 0x8000_0000];
const SVE2_SH_D: &[u64] = &[0, 1, 63, 64];

fn emit_sve2_data(src: &mut String, label: &str, directive: &str, values: &[u64]) {
    use std::fmt::Write as _;
    writeln!(src, "{label}:").unwrap();
    write!(src, "  {directive} ").unwrap();
    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            src.push_str(", ");
        }
        write!(src, "0x{value:x}").unwrap();
    }
    src.push('\n');
}

/// Build a freestanding SVE2 integer guest. Every op is exercised at B/H/S/D with a partial
/// predicate for the destructive forms (so inactive lanes prove merging) and at least one
/// all-active form. The first wave added SQSUB/UQSUB, SHADD/UHADD, SQABS/SQNEG,
/// SQDMULH/SQRDMULH, register shifts, the five compare mnemonics and single/two-register TBL.
/// The second wave adds the six compare-with-immediate/zero forms, the unpredicated
/// SMAX/SMIN/UMAX/UMIN immediates, SHSUB/UHSUB/URHADD, MLA/MLS/MAD, the SXTB-UXTW extension
/// family, and every long form (widening arithmetic/multiplies/accumulates with both halves,
/// SSHLL/USHLL across the shift range, the narrowing shifts with the destination pre-seeded so
/// the B zeroing and T merge are visible, and the narrowing extracts). The compare dumps store an
/// INDEX pattern gated by the result predicate, so inactive destination bits are visible as
/// zeroes; the dump also records FPSR to pin that SVE saturation leaves it alone.
fn sve2_guest(include_uqxtn: bool) -> String {
    use std::fmt::Write as _;
    let mut src = String::new();
    src.push_str(
        ".text\n.global _start\n_start:\n  cntb x20\n  adr x12, out\n  ptrue p7.b, all\n  ptrue p0.b, all\n",
    );
    for (size, ld, st, bits, vl) in [
        ("b", "ld1b", "st1b", 8u32, 7u32),
        ("h", "ld1h", "st1h", 16, 6),
        ("s", "ld1w", "st1w", 32, 4),
        ("d", "ld1d", "st1d", 64, 3),
    ] {
        writeln!(src, "  ptrue p1.{size}, vl{vl}").unwrap();
        for op in [
            "smax", "smin", "umax", "umin", "mul", "sabd", "uabd", "srhadd",
        ] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, p1/m, z2.{size}, z3.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        for (op, pred) in [("sqadd", "p1"), ("uqadd", "p0")] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, {pred}/m, z2.{size}, z3.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        for op in ["abs", "neg"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z0.{size}}}, p7/z, [x10]\n  index z2.{size}, #1, #1\n  {op} z2.{size}, p1/m, z0.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        for (op, shift) in [("lsl", bits - 1), ("lsr", bits), ("asr", bits)] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {op} z2.{size}, p1/m, z2.{size}, #{shift}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        for (op, shift) in [("lsl", bits - 1), ("lsr", bits), ("asr", bits)] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z0.{size}}}, p7/z, [x10]\n  {op} z2.{size}, z0.{size}, #{shift}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        for (op, shift) in [("sri", bits / 2), ("sli", bits / 2)] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z0.{size}}}, p7/z, [x11]\n  {op} z2.{size}, z0.{size}, #{shift}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Saturating subtract and halving add, merging under the partial p1.
        for op in ["sqsub", "uqsub", "shadd", "uhadd"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, p1/m, z2.{size}, z3.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Saturating unary forms over an INDEX-seeded destination.
        for op in ["sqabs", "sqneg"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z0.{size}}}, p7/z, [x10]\n  index z2.{size}, #1, #1\n  {op} z2.{size}, p1/m, z0.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Unpredicated saturating doubling multiply high.
        for op in ["sqdmulh", "sqrdmulh"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z4.{size}, z2.{size}, z3.{size}\n  {st} {{z4.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Variable shifts by register, including amounts at and beyond the element width.
        for op in ["asr", "lsr", "lsl"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, sh_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, p1/m, z2.{size}, z3.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Predicate-writing compares. The destination predicate P2 gates a byte store of the
        // INDEX pattern in Z0, so inactive bytes stay zero and active element positions show
        // their lane index.
        for op in ["cmpeq", "cmpgt", "cmpge", "cmplt", "cmple"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  index z0.b, #0, #1\n  {op} p2.{size}, p1/z, z2.{size}, z3.{size}\n  st1b {{z0.b}}, p2, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // TBL single- and two-register tables.
        writeln!(
            src,
            "  adr x10, a_{size}\n  adr x11, idx_{size}\n  {ld} {{z4.{size}}}, p7/z, [x10]\n  {ld} {{z7.{size}}}, p7/z, [x11]\n  tbl z6.{size}, {{z4.{size}}}, z7.{size}\n  {st} {{z6.{size}}}, p7, [x12]\n  add x12, x12, #32"
        )
        .unwrap();
        writeln!(
            src,
            "  adr x10, b_{size}\n  {ld} {{z5.{size}}}, p7/z, [x10]\n  tbl z6.{size}, {{z4.{size}, z5.{size}}}, z7.{size}\n  {st} {{z6.{size}}}, p7, [x12]\n  add x12, x12, #32"
        )
        .unwrap();

        // Compare with a signed immediate. The #0 rows are the architectural compare-with-zero
        // forms; the rest pin the sign extension of the 5-bit immediate.
        for (op, imm) in [
            ("cmpeq", 0),
            ("cmpne", 0),
            ("cmpgt", 0),
            ("cmpge", 0),
            ("cmplt", 0),
            ("cmple", 0),
            ("cmpgt", -5),
            ("cmpge", 7),
            ("cmplt", -16),
            ("cmple", 15),
        ] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  index z0.b, #0, #1\n  {op} p2.{size}, p1/z, z2.{size}, #{imm}\n  st1b {{z0.b}}, p2, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Unpredicated min/max with an 8-bit immediate, including the saturated signed cases.
        for (op, imm) in [("smax", -5), ("smin", 7), ("umax", 200), ("umin", 5)] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {op} z2.{size}, z2.{size}, #{imm}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Halving subtract and unsigned rounding halving add, merging under the partial p1.
        for op in ["shsub", "uhsub", "urhadd"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, p1/m, z2.{size}, z3.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Multiply-add family: MLA/MLS read two sources, MAD reads the addend from the fourth
        // operand and the multiplicand from the destination.
        for op in ["mla", "mls"] {
            writeln!(
                src,
                "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {op} z2.{size}, p1/m, z3.{size}, z4.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        writeln!(
            src,
            "  adr x10, a_{size}\n  adr x11, b_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  {ld} {{z3.{size}}}, p7/z, [x11]\n  {ld} {{z4.{size}}}, p7/z, [x10]\n  mad z2.{size}, p1/m, z3.{size}, z4.{size}\n  {st} {{z2.{size}}}, p7, [x12]\n  add x12, x12, #32"
        )
        .unwrap();
        // Sign/zero extension of the low half of each active element, merging into an
        // INDEX-seeded destination.
        // Byte elements have no narrower source, so only H/S/D have an extend form.
        let extend_ops: &[&str] = match size {
            "b" => &[],
            "h" => &["sxtb", "uxtb"],
            "s" => &["sxth", "uxth"],
            _ => &["sxtw", "uxtw"],
        };
        for op in extend_ops {
            writeln!(
                src,
                "  adr x10, a_{size}\n  {ld} {{z2.{size}}}, p7/z, [x10]\n  index z5.{size}, #1, #1\n  {op} z5.{size}, p1/m, z2.{size}\n  {st} {{z5.{size}}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
    }
    // The SVE2 long families. Each pair is (source size, destination size): widening reads the
    // narrow source and writes the wide destination, narrowing does the reverse.
    for (ssize, dsize, src_ld, dst_st, src_bits, dst_ld, dst_st2) in [
        ("b", "h", "ld1b", "st1h", 8u32, "ld1h", "st1h"),
        ("h", "s", "ld1h", "st1w", 16, "ld1w", "st1w"),
        ("s", "d", "ld1w", "st1d", 32, "ld1d", "st1d"),
    ] {
        let _ = (dst_st, dst_st2);
        for (op, suffix) in [
            ("saddl", "b"),
            ("saddl", "t"),
            ("uaddl", "b"),
            ("uaddl", "t"),
            ("ssubl", "b"),
            ("ssubl", "t"),
            ("usubl", "b"),
            ("usubl", "t"),
            ("sabdl", "b"),
            ("sabdl", "t"),
            ("uabdl", "b"),
            ("uabdl", "t"),
            ("smull", "b"),
            ("smull", "t"),
            ("umull", "b"),
            ("umull", "t"),
            ("sqdmull", "b"),
            ("sqdmull", "t"),
        ] {
            writeln!(
                src,
                "  adr x10, a_{ssize}\n  adr x11, b_{ssize}\n  {src_ld} {{z2.{ssize}}}, p7/z, [x10]\n  {src_ld} {{z3.{ssize}}}, p7/z, [x11]\n  {op}{suffix} z4.{dsize}, z2.{ssize}, z3.{ssize}\n  st1b {{z4.b}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Saturating doubling multiply, long, accumulating into an INDEX-seeded destination.
        for (op, suffix) in [
            ("sqdmlal", "b"),
            ("sqdmlal", "t"),
            ("sqdmlsl", "b"),
            ("sqdmlsl", "t"),
        ] {
            writeln!(
                src,
                "  adr x10, a_{ssize}\n  adr x11, b_{ssize}\n  {src_ld} {{z2.{ssize}}}, p7/z, [x10]\n  {src_ld} {{z3.{ssize}}}, p7/z, [x11]\n  index z4.{dsize}, #1, #1\n  {op}{suffix} z4.{dsize}, z2.{ssize}, z3.{ssize}\n  st1b {{z4.b}}, p7, [x12]\n  add x12, x12, #32"
            )
            .unwrap();
        }
        // Shift left long at the bottom, middle and top of the allowed shift range.
        for (op, suffix) in [
            ("sshll", "b"),
            ("sshll", "t"),
            ("ushll", "b"),
            ("ushll", "t"),
        ] {
            for shift in [0, 1, src_bits - 1] {
                writeln!(
                    src,
                    "  adr x10, a_{ssize}\n  {src_ld} {{z2.{ssize}}}, p7/z, [x10]\n  {op}{suffix} z4.{dsize}, z2.{ssize}, #{shift}\n  st1b {{z4.b}}, p7, [x12]\n  add x12, x12, #32"
                )
                .unwrap();
            }
        }
        // Narrowing shifts: pre-seed the destination so the B form's zeroing and the T form's
        // merge are both visible in the dump.
        for op in [
            "shrn", "sqshrn", "sqshrun", "uqshrn", "sqrshrn", "uqrshrn", "sqrshrun",
        ] {
            for suffix in ['b', 't'] {
                for shift in [1, 2, src_bits] {
                    writeln!(
                        src,
                        "  adr x10, a_{dsize}\n  {dst_ld} {{z2.{dsize}}}, p7/z, [x10]\n  index z5.{ssize}, #1, #1\n  {op}{suffix} z5.{ssize}, z2.{dsize}, #{shift}\n  st1b {{z5.b}}, p7, [x12]\n  add x12, x12, #32"
                    )
                    .unwrap();
                }
            }
        }
        // Saturating narrowing extracts. qemu 8.2.2 writes zero for UQXTN at VL=2048, so the
        // 2048-bit sweep uses the variant without this family and the 128..1024 sweep pins it.
        for op in ["sqxtn", "sqxtun", "uqxtn"] {
            if op == "uqxtn" && !include_uqxtn {
                continue;
            }
            for suffix in ['b', 't'] {
                writeln!(
                    src,
                    "  adr x10, a_{dsize}\n  {dst_ld} {{z2.{dsize}}}, p7/z, [x10]\n  index z5.{ssize}, #1, #1\n  {op}{suffix} z5.{ssize}, z2.{dsize}\n  st1b {{z5.b}}, p7, [x12]\n  add x12, x12, #32"
                )
                .unwrap();
            }
        }
    }
    // Every dump block stores cntb bytes at the current VL, so advance by the runtime value
    // rather than a compiled-in 32.
    src = src.replace("add x12, x12, #32", "add x12, x12, x20");
    src.push_str("  mrs x5, fpsr\n  str x5, [x12]\n  add x12, x12, #8\n");
    let blocks = sve2_dump_blocks(&src);
    let max_bytes = blocks * 256 + 8 + 64;
    writeln!(
        src,
        "  mov x0, #1\n  adr x1, out\n  mov x2, #{blocks}\n  mul x2, x20, x2\n  add x2, x2, #8\n  mov x8, #64\n  svc #0\n  mov x0, #0\n  mov x8, #93\n  svc #0"
    )
    .unwrap();
    src.push_str(".data\n.align 4\n");
    emit_sve2_data(&mut src, "a_b", ".byte", SVE2_A_B);
    emit_sve2_data(&mut src, "b_b", ".byte", SVE2_B_B);
    emit_sve2_data(&mut src, "a_h", ".hword", SVE2_A_H);
    emit_sve2_data(&mut src, "b_h", ".hword", SVE2_B_H);
    emit_sve2_data(&mut src, "a_s", ".word", SVE2_A_S);
    emit_sve2_data(&mut src, "b_s", ".word", SVE2_B_S);
    emit_sve2_data(&mut src, "a_d", ".quad", SVE2_A_D);
    emit_sve2_data(&mut src, "b_d", ".quad", SVE2_B_D);
    emit_sve2_data(&mut src, "idx_b", ".byte", SVE2_IDX_B);
    emit_sve2_data(&mut src, "idx_h", ".hword", SVE2_IDX_H);
    emit_sve2_data(&mut src, "idx_s", ".word", SVE2_IDX_S);
    emit_sve2_data(&mut src, "idx_d", ".quad", SVE2_IDX_D);
    emit_sve2_data(&mut src, "sh_b", ".byte", SVE2_SH_B);
    emit_sve2_data(&mut src, "sh_h", ".hword", SVE2_SH_H);
    emit_sve2_data(&mut src, "sh_s", ".word", SVE2_SH_S);
    emit_sve2_data(&mut src, "sh_d", ".quad", SVE2_SH_D);
    writeln!(src, "out:\n  .skip {max_bytes}").unwrap();
    src
}

/// Emit one VL-sized dump of register z and advance the output pointer.
fn pm_dump(src: &mut String, blocks: &mut usize, z: u32, width: &str) {
    use std::fmt::Write as _;
    let suffix = if width == "w" { "s" } else { width };
    writeln!(src, "  st1{width} {{z{z}.{suffix}}}, p0, [x10]").unwrap();
    writeln!(src, "  add x10, x10, x11").unwrap();
    *blocks += 1;
}

fn pm_load(src: &mut String, label: &str, mnemonic: &str, z: u32, size: &str) {
    use std::fmt::Write as _;
    writeln!(src, "  adr x0, {label}").unwrap();
    writeln!(src, "  {mnemonic} {{z{z}.{size}}}, p0/z, [x0]").unwrap();
}

/// Guest exercising the SVE2 permute and memory families. Every family stores whole vectors,
/// so the expected dump length is blocks * VL / 8 at every vector length.
fn permute_memory_guest() -> (String, usize) {
    use std::fmt::Write as _;
    let mut src = String::from(
        ".text\n.global _start\n_start:\n  adr x10, out\n  ptrue p0.b, all\n  cntb x11\n  mov w12, #255\n  dup z7.b, w12\n",
    );
    let mut blocks = 0usize;

    // Vector ZIP/UZP/TRN at all four element sizes.
    for (size, mnemonic) in [("b", "ld1b"), ("h", "ld1h"), ("s", "ld1w"), ("d", "ld1d")] {
        pm_load(&mut src, "in0", mnemonic, 0, size);
        pm_load(&mut src, "in1", mnemonic, 1, size);
        for kind in ["zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"] {
            writeln!(src, "  {kind} z2.{size}, z0.{size}, z1.{size}").unwrap();
            pm_dump(&mut src, &mut blocks, 2, "b");
        }
    }

    // Predicate permutes. The two source masks are distinct but nested, so every permutation
    // produces a different bit pattern at every VL.
    src.push_str("  index z3.b, #0, #1\n");
    src.push_str("  cmpgt p1.b, p0/z, z3.b, #8\n");
    src.push_str("  cmpgt p2.b, p0/z, z3.b, #12\n");
    for kind in ["zip1", "zip2", "uzp1", "uzp2", "trn1", "trn2"] {
        writeln!(src, "  {kind} p3.b, p1.b, p2.b").unwrap();
        src.push_str("  mov z2.b, p3/m, z7.b\n");
        pm_dump(&mut src, &mut blocks, 2, "b");
    }

    // BSL/EOR3/BCAX (.D only, destructive).
    pm_load(&mut src, "in0", "ld1d", 0, "d");
    pm_load(&mut src, "in1", "ld1d", 1, "d");
    pm_load(&mut src, "in2", "ld1d", 2, "d");
    for kind in ["bsl", "eor3", "bcax"] {
        pm_load(&mut src, "in0", "ld1d", 0, "d");
        writeln!(src, "  {kind} z0.d, z0.d, z1.d, z2.d").unwrap();
        pm_dump(&mut src, &mut blocks, 0, "b");
    }

    // REV and the predicated REVB/REVH/REVW.
    for (size, mnemonic) in [("b", "ld1b"), ("h", "ld1h"), ("s", "ld1w"), ("d", "ld1d")] {
        pm_load(&mut src, "in0", mnemonic, 0, size);
        writeln!(src, "  rev z1.{size}, z0.{size}").unwrap();
        pm_dump(&mut src, &mut blocks, 1, "b");
    }
    pm_load(&mut src, "in0", "ld1h", 0, "h");
    src.push_str("  revb z1.h, p0/m, z0.h\n");
    pm_dump(&mut src, &mut blocks, 1, "b");
    pm_load(&mut src, "in0", "ld1w", 0, "s");
    src.push_str("  revh z1.s, p0/m, z0.s\n");
    pm_dump(&mut src, &mut blocks, 1, "b");
    pm_load(&mut src, "in0", "ld1d", 0, "d");
    src.push_str("  revw z1.d, p0/m, z0.d\n");
    pm_dump(&mut src, &mut blocks, 1, "b");

    // Sign-extending contiguous loads.
    src.push_str("  adr x0, in0\n");
    src.push_str("  ld1sb {z0.s}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "w");
    src.push_str("  ld1sh {z0.s}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "w");
    src.push_str("  ld1sw {z0.d}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "d");
    src.push_str("  ld1sb {z0.d}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "d");
    src.push_str("  ld1sh {z0.d}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "d");

    // Broadcast and quadword-replicate loads.
    for load in [
        "ld1rb {z0.b}, p0/z, [x0, #1]",
        "ld1rh {z0.h}, p0/z, [x0, #2]",
        "ld1rw {z0.s}, p0/z, [x0, #4]",
        "ld1rd {z0.d}, p0/z, [x0, #8]",
        "ld1rqb {z0.b}, p0/z, [x0, #16]",
        "ld1rqh {z0.h}, p0/z, [x0, #16]",
        "ld1rqw {z0.s}, p0/z, [x0, #16]",
        "ld1rqd {z0.d}, p0/z, [x0, #16]",
    ] {
        writeln!(src, "  {load}").unwrap();
        pm_dump(&mut src, &mut blocks, 0, "b");
    }

    // Structured loads: LD2/LD3/LD4 at every element size, plus one immediate-offset form.
    for (size, mnemonic, nregs) in [
        ("b", "ld1b", 2u32),
        ("h", "ld1h", 3),
        ("s", "ld1w", 4),
        ("d", "ld1d", 2),
    ] {
        pm_load(&mut src, "in0", mnemonic, 0, size);
        match size {
            "b" => src.push_str("  ld2b {z0.b, z1.b}, p0/z, [x0]\n"),
            "h" => src.push_str("  ld3h {z0.h, z1.h, z2.h}, p0/z, [x0]\n"),
            "s" => src.push_str("  ld4w {z0.s, z1.s, z2.s, z3.s}, p0/z, [x0]\n"),
            _ => src.push_str("  ld2d {z0.d, z1.d}, p0/z, [x0]\n"),
        }
        for r in 0..nregs {
            pm_dump(&mut src, &mut blocks, r, "b");
        }
    }
    src.push_str("  adr x0, in0\n");
    src.push_str("  ld2b {z0.b, z1.b}, p0/z, [x0, #2, mul vl]\n");
    pm_dump(&mut src, &mut blocks, 0, "b");
    pm_dump(&mut src, &mut blocks, 1, "b");

    // Structured stores: write a list to scratch, load it back and dump.
    for (size, mnemonic, st, ld, nregs) in [
        (
            "b",
            "ld1b",
            "st2b {z0.b, z1.b}, p0, [x9]",
            "ld2b {z2.b, z3.b}, p0/z, [x9]",
            2u32,
        ),
        (
            "h",
            "ld1h",
            "st3h {z0.h, z1.h, z2.h}, p0, [x9]",
            "ld3h {z2.h, z3.h, z4.h}, p0/z, [x9]",
            3,
        ),
        (
            "s",
            "ld1w",
            "st4w {z0.s, z1.s, z2.s, z3.s}, p0, [x9]",
            "ld4w {z2.s, z3.s, z4.s, z5.s}, p0/z, [x9]",
            4,
        ),
        (
            "d",
            "ld1d",
            "st2d {z0.d, z1.d}, p0, [x9]",
            "ld2d {z2.d, z3.d}, p0/z, [x9]",
            2,
        ),
    ] {
        src.push_str("  adr x9, scratch\n");
        for r in 0..nregs {
            let label = format!("in{r}");
            pm_load(&mut src, &label, mnemonic, r, size);
        }
        writeln!(src, "  {st}").unwrap();
        writeln!(src, "  {ld}").unwrap();
        for r in 0..nregs {
            pm_dump(&mut src, &mut blocks, 2 + r, "b");
        }
    }

    // Gather/scatter with 32-bit unsigned, 32-bit signed and 64-bit indices.
    src.push_str("  adr x0, in0\n  add x0, x0, #64\n");
    src.push_str("  index z2.s, #0, #3\n");
    src.push_str("  ld1b {z0.s}, p0/z, [x0, z2.s, uxtw]\n");
    pm_dump(&mut src, &mut blocks, 0, "w");
    src.push_str("  index z2.s, #-4, #2\n");
    src.push_str("  ld1sb {z0.s}, p0/z, [x0, z2.s, sxtw]\n");
    pm_dump(&mut src, &mut blocks, 0, "w");
    src.push_str("  index z2.d, #0, #2\n");
    src.push_str("  ld1sw {z0.d}, p0/z, [x0, z2.d]\n");
    pm_dump(&mut src, &mut blocks, 0, "d");
    src.push_str("  index z2.d, #0, #1\n");
    src.push_str("  ld1d {z0.d}, p0/z, [x0, z2.d]\n");
    pm_dump(&mut src, &mut blocks, 0, "d");
    src.push_str("  adr x9, scratch\n");
    src.push_str("  index z0.s, #0, #1\n");
    src.push_str("  index z2.s, #0, #2\n");
    src.push_str("  st1b {z0.s}, p0, [x9, z2.s, uxtw]\n");
    src.push_str("  ld1b {z2.b}, p0/z, [x9]\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    src.push_str("  index z2.s, #0, #4\n");
    src.push_str("  st1w {z0.s}, p0, [x9, z2.s, uxtw]\n");
    src.push_str("  ld1w {z2.s}, p0/z, [x9]\n");
    pm_dump(&mut src, &mut blocks, 2, "w");

    // First-fault and non-fault loads on mapped memory.
    src.push_str("  adr x0, in0\n  mov x1, #0\n");
    src.push_str("  setffr\n");
    src.push_str("  ldff1b {z0.b}, p0/z, [x0, x1]\n");
    pm_dump(&mut src, &mut blocks, 0, "b");
    src.push_str("  rdffr p1.b\n  mov z1.b, p1/m, z7.b\n");
    pm_dump(&mut src, &mut blocks, 1, "b");
    src.push_str("  ldnf1b {z0.b}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "b");
    src.push_str("  ldnf1w {z0.s}, p0/z, [x0]\n");
    pm_dump(&mut src, &mut blocks, 0, "w");

    // Write the whole dump and exit.
    src.push_str(
        "  mov x0, #1\n  adr x1, out\n  sub x2, x10, x1\n  mov x8, #64\n  svc #0\n  mov x0, #0\n  mov x8, #93\n  svc #0\n",
    );

    src.push_str(".data\n.balign 16\n");
    for (name, seed) in [("in0", 7u32), ("in1", 11), ("in2", 13), ("in3", 17)] {
        writeln!(src, "{name}:").unwrap();
        for row in 0..128 {
            let mut line = String::from("  .byte ");
            for col in 0..16 {
                if col != 0 {
                    line.push(',');
                }
                let value = (row * 16 + col) as u32 * seed + 3;
                write!(line, "{}", value & 0xff).unwrap();
            }
            src.push_str(&line);
            src.push('\n');
        }
    }
    src.push_str("scratch:\n  .skip 4096\nout:\n  .skip 65536\n");
    (src, blocks)
}

/// Materialise one predicate through a full-vector MOV and dump the vector.
fn pdump(src: &mut String, blocks: &mut usize, p: u32) {
    use std::fmt::Write as _;
    writeln!(src, "  mov z9.b, p{p}/m, z7.b").unwrap();
    pm_dump(src, blocks, 9, "b");
}

/// Dump the current NZCV image as a whole vector.
fn pflags(src: &mut String, blocks: &mut usize) {
    src.push_str("  mrs x5, nzcv\n  dup z9.d, x5\n");
    pm_dump(src, blocks, 9, "b");
}

/// Guest exercising the dot products, MATCH/NMATCH, HISTCNT/HISTSEG, COMPACT and the SVE1
/// predicate families.
///
/// Every dump block is exactly one vector long (ST1B with an all-true predicate and the block
/// pointer advanced by CNTB), so the expected length is blocks * VL / 8 at every vector
/// length. Predicate results are materialised with MOV Z.b, P/m, Z.b against a 0xFF vector;
/// NZCV images come from MRS/DUP after the flag-setting instructions.
fn predicate_dot_guest(include_indexed_doubleword: bool) -> (String, usize) {
    use std::fmt::Write as _;
    let mut src = String::from(
        ".text\n.global _start\n_start:\n  adr x10, out\n  ptrue p0.b, all\n  cntb x11\n  mov w12, #255\n  dup z7.b, w12\n  mov w13, #0x1234\n  mov x13, #0x5678\n",
    );
    let mut blocks = 0usize;

    // Dot products: both vector forms, then every indexed form including the mixed signs.
    for (mnemonic, load, size, seed) in [
        ("sdot z2.s, z0.b, z1.b", "ld1b", "b", "dup z2.s, w13"),
        ("udot z2.s, z0.b, z1.b", "ld1b", "b", "dup z2.s, w13"),
        ("sdot z2.d, z0.h, z1.h", "ld1h", "h", "dup z2.d, x13"),
        ("udot z2.d, z0.h, z1.h", "ld1h", "h", "dup z2.d, x13"),
    ] {
        pm_load(&mut src, "in0", load, 0, size);
        pm_load(&mut src, "in1", load, 1, size);
        writeln!(src, "  {seed}").unwrap();
        writeln!(src, "  {mnemonic}").unwrap();
        pm_dump(&mut src, &mut blocks, 2, "b");
    }
    for (mnemonic, load, size, seed) in [
        ("sdot z2.s, z0.b, z1.b[2]", "ld1b", "b", "dup z2.s, w13"),
        ("udot z2.s, z0.b, z1.b[3]", "ld1b", "b", "dup z2.s, w13"),
        ("sdot z2.d, z0.h, z1.h[1]", "ld1h", "h", "dup z2.d, x13"),
        ("udot z2.d, z0.h, z1.h[0]", "ld1h", "h", "dup z2.d, x13"),
        ("sudot z2.s, z0.b, z1.b[1]", "ld1b", "b", "dup z2.s, w13"),
        ("usdot z2.s, z0.b, z1.b[2]", "ld1b", "b", "dup z2.s, w13"),
    ] {
        // qemu 8.2.2 miscomputes the 128-bit segment base of the 16-bit-to-64-bit indexed
        // forms above a 256-bit vector length, so the 512+ sweep omits just these two.
        if !include_indexed_doubleword && size == "h" {
            continue;
        }
        pm_load(&mut src, "in0", load, 0, size);
        pm_load(&mut src, "in1", load, 1, size);
        writeln!(src, "  {seed}").unwrap();
        writeln!(src, "  {mnemonic}").unwrap();
        pm_dump(&mut src, &mut blocks, 2, "b");
    }

    // MATCH/NMATCH: all-active and segment-limited governing predicates, both element sizes.
    pm_load(&mut src, "in0", "ld1b", 0, "b");
    pm_load(&mut src, "in1", "ld1b", 1, "b");
    src.push_str("  ptrue p1.b, vl4\n");
    for mnemonic in [
        "match p5.b, p0/z, z0.b, z1.b",
        "nmatch p5.b, p0/z, z0.b, z1.b",
        "match p5.b, p1/z, z0.b, z1.b",
        "nmatch p5.b, p1/z, z0.b, z1.b",
    ] {
        writeln!(src, "  {mnemonic}").unwrap();
        pdump(&mut src, &mut blocks, 5);
        pflags(&mut src, &mut blocks);
    }
    pm_load(&mut src, "in0", "ld1h", 0, "h");
    pm_load(&mut src, "in1", "ld1h", 1, "h");
    for mnemonic in [
        "match p5.h, p1/z, z0.h, z1.h",
        "nmatch p5.h, p1/z, z0.h, z1.h",
    ] {
        writeln!(src, "  {mnemonic}").unwrap();
        pdump(&mut src, &mut blocks, 5);
        pflags(&mut src, &mut blocks);
    }

    // HISTCNT at both element sizes and HISTSEG.
    pm_load(&mut src, "in0", "ld1w", 0, "s");
    pm_load(&mut src, "in1", "ld1w", 1, "s");
    src.push_str("  histcnt z2.s, p0/z, z0.s, z1.s\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    src.push_str("  histcnt z2.s, p1/z, z0.s, z1.s\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    pm_load(&mut src, "in0", "ld1d", 0, "d");
    pm_load(&mut src, "in1", "ld1d", 1, "d");
    src.push_str("  histcnt z2.d, p0/z, z0.d, z1.d\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    pm_load(&mut src, "in0", "ld1b", 0, "b");
    pm_load(&mut src, "in1", "ld1b", 1, "b");
    src.push_str("  histseg z2.b, z0.b, z1.b\n");
    pm_dump(&mut src, &mut blocks, 2, "b");

    // COMPACT with a partial predicate at both implemented element sizes, plus all-active.
    pm_load(&mut src, "in0", "ld1w", 0, "s");
    src.push_str("  ptrue p2.b, vl8\n");
    src.push_str("  compact z2.s, p1, z0.s\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    pm_load(&mut src, "in0", "ld1d", 0, "d");
    src.push_str("  compact z2.d, p2, z0.d\n");
    pm_dump(&mut src, &mut blocks, 2, "b");
    pm_load(&mut src, "in0", "ld1w", 0, "s");
    src.push_str("  compact z2.s, p0, z0.s\n");
    pm_dump(&mut src, &mut blocks, 2, "b");

    // CNTP and INCP at every element size with full and partial predicates.
    for (size, load) in [("b", "ld1b"), ("h", "ld1h"), ("s", "ld1w"), ("d", "ld1d")] {
        pm_load(&mut src, "in0", load, 0, size);
        for (pg, pn) in [("p0", "p0"), ("p0", "p1"), ("p1", "p2")] {
            writeln!(src, "  cntp x5, {pg}, {pn}.{size}").unwrap();
            src.push_str("  dup z2.d, x5\n");
            pm_dump(&mut src, &mut blocks, 2, "b");
        }
        for pn in ["p0", "p1", "p2"] {
            writeln!(src, "  incp x5, {pn}.{size}").unwrap();
            src.push_str("  dup z2.d, x5\n");
            pm_dump(&mut src, &mut blocks, 2, "b");
        }
    }

    // PFIRST: the first element of Pg is merged into the old Pdn, including an empty Pg.
    src.push_str("  ptrue p2.b, vl2\n");
    src.push_str("  pfirst p2.b, p1, p2.b\n");
    pdump(&mut src, &mut blocks, 2);
    pflags(&mut src, &mut blocks);
    src.push_str("  pfalse p6.b\n");
    src.push_str("  pfirst p2.b, p6, p2.b\n");
    pdump(&mut src, &mut blocks, 2);
    pflags(&mut src, &mut blocks);

    // PNEXT walks the elements Pv activates, in .B and then in .H.
    src.push_str("  ptrue p2.b, vl2\n  ptrue p3.b, vl8\n");
    for _ in 0..2 {
        src.push_str("  pnext p2.b, p3, p2.b\n");
        pdump(&mut src, &mut blocks, 2);
        pflags(&mut src, &mut blocks);
    }
    for _ in 0..2 {
        src.push_str("  pnext p2.h, p3, p2.h\n");
        pdump(&mut src, &mut blocks, 2);
        pflags(&mut src, &mut blocks);
    }

    // BRKA/BRKB in both the zeroing and merging forms.
    src.push_str("  ptrue p1.b, vl4\n  ptrue p2.b, vl2\n  ptrue p3.b, vl8\n");
    for mnemonic in [
        "brka p3.b, p1/z, p2.b",
        "brkb p3.b, p1/z, p2.b",
        "brka p3.b, p1/m, p2.b",
        "brkb p3.b, p1/m, p2.b",
    ] {
        writeln!(src, "  {mnemonic}").unwrap();
        pdump(&mut src, &mut blocks, 3);
    }

    // Predicate logicals, NOT, MOV and SEL.
    for mnemonic in [
        "and p3.b, p0/z, p1.b, p2.b",
        "orr p3.b, p0/z, p1.b, p2.b",
        "eor p3.b, p0/z, p1.b, p2.b",
        "bic p3.b, p0/z, p1.b, p2.b",
        "orn p3.b, p0/z, p1.b, p2.b",
        "not p3.b, p0/z, p1.b",
        "mov p3.b, p1.b",
        "mov p3.b, p1/m, p2.b",
        "sel p3.b, p1, p2.b, p0.b",
    ] {
        writeln!(src, "  {mnemonic}").unwrap();
        pdump(&mut src, &mut blocks, 3);
    }

    src.push_str(
        "  mov x0, #1\n  adr x1, out\n  sub x2, x10, x1\n  mov x8, #64\n  svc #0\n  mov x0, #0\n  mov x8, #93\n  svc #0\n",
    );
    src.push_str(".data\n.balign 16\n");
    for (name, seed) in [("in0", 7u32), ("in1", 11)] {
        writeln!(src, "{name}:").unwrap();
        for row in 0..32 {
            let mut line = String::from("  .byte ");
            for col in 0..16 {
                if col != 0 {
                    line.push(',');
                }
                let value = (row * 16 + col) as u32 * seed + 3;
                write!(line, "{}", value & 0xff).unwrap();
            }
            src.push_str(&line);
            src.push('\n');
        }
    }
    src.push_str("out:\n  .skip 65536\n");
    (src, blocks)
}

/// Guest for the FEAT_SVE2 widening half-precision multiply-add long forms.
///
/// Every block reloads the single-precision accumulator, loads the two half vectors and dumps
/// the whole destination, so the indexed forms and both pair halves are compared across every
/// vector length. qemu 8.2 implements the vector and indexed forms.
fn fp_mla_long_guest() -> (String, usize) {
    const HALF_A: [u16; 16] = [
        0x3c00, 0x3e00, 0x4000, 0xc100, 0x3400, 0x4200, 0x4400, 0xbc00, 0x3800, 0x4800, 0xc400,
        0x4600, 0x3000, 0x4900, 0xb800, 0x4100,
    ];
    const HALF_B: [u16; 16] = [
        0x3800, 0xbe00, 0x4200, 0x3400, 0x4000, 0xc000, 0x3c00, 0x4400, 0x3a00, 0xb400, 0x4800,
        0x3800, 0xc600, 0x3d00, 0x35c0, 0xc300,
    ];
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, a_h
  adr x11, b_h
  adr x14, acc_s
  ptrue p7.b, all
"#,
    );
    let blocks = [
        "fmlalb z0.s, z1.h, z2.h",
        "fmlalt z0.s, z1.h, z2.h",
        "fmlslb z0.s, z1.h, z2.h",
        "fmlslt z0.s, z1.h, z2.h",
        "fmlalb z0.s, z1.h, z2.h[3]",
        "fmlalt z0.s, z1.h, z2.h[7]",
        "fmlslb z0.s, z1.h, z2.h[0]",
        "fmlslt z0.s, z1.h, z2.h[4]",
    ];
    for instruction in blocks {
        src.push_str("  ld1w {z0.s}, p7/z, [x14]\n");
        src.push_str("  ld1h {z1.h}, p7/z, [x10]\n");
        src.push_str("  ld1h {z2.h}, p7/z, [x11]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1w {z0.s}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
    }
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let accumulators: Vec<u32> = (0..64)
        .map(|i| {
            let value = if i % 3 == 0 {
                1.5 + i as f32 * 0.25
            } else {
                -(0.5 + i as f32 * 0.125)
            };
            value.to_bits()
        })
        .collect();
    push_words(&mut src, "acc_s", &accumulators);
    let mut halves = Vec::with_capacity(128);
    for i in 0..128 {
        halves.push(HALF_A[i % HALF_A.len()]);
    }
    push_half(&mut src, "a_h", &halves);
    halves.clear();
    for i in 0..128 {
        halves.push(HALF_B[i % HALF_B.len()]);
    }
    push_half(&mut src, "b_h", &halves);
    src.push_str("out:\n  .skip 65536\n");
    (src, blocks.len())
}

/// Guest for the FEAT_SVE2 pairwise operations, the unpredicated MUL and the greater-than
/// WHILE predicates.
///
/// The integer pairwise blocks use a quarter-width predicate so the merging of inactive
/// destination elements is visible; the floating-point blocks include quiet/signalling NaNs,
/// infinities and signed zeroes so the propagating (FMAXP/FMINP) and number (FMAXNMP/FMINNMP)
/// forms differ in the dump. Each block stores one vector.
fn pairwise_mul_while_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, a_b
  adr x11, b_b
  adr x13, a_h
  adr x14, b_h
  adr x15, a_s
  adr x16, b_s
  adr x17, a_d
  adr x18, b_d
  adr x19, fill_b
  ptrue p7.b, all
  ptrue p1.b, vl8
  ptrue p2.b, vl4
"#,
    );
    let mut blocks = 0usize;
    // Integer pairwise at every element size, with a quarter-width predicate.
    for (size, load, a_base, b_base, pred) in [
        ("b", "ld1b", "x10", "x11", "p2"),
        ("h", "ld1h", "x13", "x14", "p1"),
        ("s", "ld1w", "x15", "x16", "p1"),
        ("d", "ld1d", "x17", "x18", "p1"),
    ] {
        for op in ["addp", "smaxp", "umaxp", "sminp", "uminp"] {
            src.push_str(&format!("  {load} {{z0.{size}}}, p7/z, [{a_base}]\n"));
            src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [{b_base}]\n"));
            src.push_str(&format!(
                "  {op} z0.{size}, {pred}/m, z0.{size}, z1.{size}\n"
            ));
            src.push_str("  st1b {z0.b}, p7, [x12]\n");
            src.push_str("  add x12, x12, x20\n");
            blocks += 1;
        }
    }
    // Floating-point pairwise at half, single and double precision.
    for (size, load, a_base, b_base, pred) in [
        ("h", "ld1h", "x13", "x14", "p1"),
        ("s", "ld1w", "x15", "x16", "p1"),
        ("d", "ld1d", "x17", "x18", "p1"),
    ] {
        for op in ["faddp", "fmaxp", "fminp", "fmaxnmp", "fminnmp"] {
            src.push_str(&format!("  {load} {{z0.{size}}}, p7/z, [{a_base}]\n"));
            src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [{b_base}]\n"));
            src.push_str(&format!(
                "  {op} z0.{size}, {pred}/m, z0.{size}, z1.{size}\n"
            ));
            src.push_str("  st1b {z0.b}, p7, [x12]\n");
            src.push_str("  add x12, x12, x20\n");
            blocks += 1;
        }
    }
    // Unpredicated MUL at every size.
    for (size, load, a_base, b_base) in [
        ("b", "ld1b", "x10", "x11"),
        ("h", "ld1h", "x13", "x14"),
        ("s", "ld1w", "x15", "x16"),
        ("d", "ld1d", "x17", "x18"),
    ] {
        src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [{a_base}]\n"));
        src.push_str(&format!("  {load} {{z2.{size}}}, p7/z, [{b_base}]\n"));
        src.push_str(&format!("  mul z3.{size}, z1.{size}, z2.{size}\n"));
        src.push_str("  st1b {z3.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // WHILEGE/GT/HI/HS: the predicate gates an INDEX byte pattern. The comparisons run at
    // .B, .H, .S and .D with equal, lower and higher limits.
    for (size, mnemonic, a, b) in [
        ("b", "whilege", "#5", "#5"),
        ("b", "whilegt", "#5", "#5"),
        ("h", "whilege", "#9", "#3"),
        ("h", "whilegt", "#3", "#9"),
        ("s", "whilehi", "#7", "#7"),
        ("s", "whilehs", "#7", "#7"),
        ("d", "whilehi", "#1", "#2"),
        ("d", "whilehs", "#2", "#1"),
    ] {
        src.push_str("  mov x1, ");
        src.push_str(a);
        src.push_str("\n  mov x2, ");
        src.push_str(b);
        src.push_str("\n  index z4.b, #0, #1\n");
        src.push_str(&format!("  {mnemonic} p3.{size}, x1, x2\n"));
        src.push_str("  st1b {z4.b}, p3, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    emit_sve2_data(&mut src, "a_b", ".byte", SVE2_A_B);
    emit_sve2_data(&mut src, "b_b", ".byte", SVE2_B_B);
    emit_sve2_data(&mut src, "a_h", ".hword", SVE2_A_H);
    emit_sve2_data(&mut src, "b_h", ".hword", SVE2_B_H);
    emit_sve2_data(&mut src, "a_s", ".word", SVE2_A_S);
    emit_sve2_data(&mut src, "b_s", ".word", SVE2_B_S);
    emit_sve2_data(&mut src, "a_d", ".quad", SVE2_A_D);
    emit_sve2_data(&mut src, "b_d", ".quad", SVE2_B_D);
    let fill: Vec<u64> = vec![0x5a; 256];
    emit_sve2_data(&mut src, "fill_b", ".byte", &fill);
    src.push_str("out:\n  .skip 65536\n");
    (src, blocks)
}

/// Guest for the FEAT_SVE2 narrowing high-half add/subtract, RSHRN, SUQADD/USQADD and the
/// saturating/rounding shifts.
///
/// Every block stores one full vector, so the output is blocks * VL / 8 bytes at every length.
/// The SUQADD/USQADD blocks use a half-width predicate so the merging behaviour is visible, and
/// the register-shift blocks use the `SVE2_SH_*` amount tables (zero, ordinary, esize-1, esize,
/// esize+1, negative and very negative).
fn narrow_shift_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, a_b
  adr x11, b_b
  adr x13, fill_b
  adr x14, a_h
  adr x15, b_h
  adr x16, a_s
  adr x17, b_s
  adr x18, a_d
  adr x19, b_d
  ptrue p7.b, all
  ptrue p1.b, vl8
"#,
    );
    let mut blocks = 0usize;
    // ADDHNB/T, RADDHNB/T, SUBHNB/T, RSUBHNB/T from halfword sources.
    for instruction in [
        "addhnb z4.b, z1.h, z2.h",
        "addhnt z4.b, z1.h, z2.h",
        "raddhnb z4.b, z1.h, z2.h",
        "raddhnt z4.b, z1.h, z2.h",
        "subhnb z4.b, z1.h, z2.h",
        "subhnt z4.b, z1.h, z2.h",
        "rsubhnb z4.b, z1.h, z2.h",
        "rsubhnt z4.b, z1.h, z2.h",
    ] {
        src.push_str("  ld1h {z1.h}, p7/z, [x14]\n");
        src.push_str("  ld1h {z2.h}, p7/z, [x15]\n");
        src.push_str("  ld1b {z4.b}, p7/z, [x13]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // The word-to-halfword forms.
    for instruction in ["addhnb z4.h, z1.s, z2.s", "rsubhnt z4.h, z1.s, z2.s"] {
        src.push_str("  ld1w {z1.s}, p7/z, [x16]\n");
        src.push_str("  ld1w {z2.s}, p7/z, [x17]\n");
        src.push_str("  ld1b {z4.b}, p7/z, [x13]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // RSHRNB/T from halfword and word sources.
    for instruction in [
        "rshrnb z4.b, z1.h, #1",
        "rshrnt z4.b, z1.h, #2",
        "rshrnb z4.b, z1.h, #8",
        "rshrnb z4.h, z1.s, #5",
    ] {
        let (load, label) = if instruction.contains(".h, z1.s") {
            ("ld1w", "s")
        } else {
            ("ld1h", "h")
        };
        src.push_str(&format!(
            "  {load} {{z1.{label}}}, p7/z, [{}]\n",
            if label == "h" { "x14" } else { "x16" }
        ));
        src.push_str("  ld1b {z4.b}, p7/z, [x13]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // SUQADD/USQADD with a half-width predicate, so inactive bytes merge from Zd.
    for instruction in [
        "suqadd z4.b, p1/m, z4.b, z2.b",
        "usqadd z4.b, p1/m, z4.b, z2.b",
    ] {
        src.push_str("  ld1b {z4.b}, p7/z, [x10]\n");
        src.push_str("  ld1b {z2.b}, p7/z, [x11]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // SQSHL/UQSHL/SQSHLU by immediate at every width.
    for (size, label, shift, load) in [
        ("b", "b_b", 1u32, "ld1b"),
        ("b", "b_b", 7, "ld1b"),
        ("h", "b_h", 15, "ld1h"),
        ("s", "b_s", 31, "ld1w"),
        ("d", "b_d", 63, "ld1d"),
    ] {
        let _ = label;
        let base = match size {
            "b" => "x11",
            "h" => "x15",
            "s" => "x17",
            _ => "x19",
        };
        for op in ["sqshl", "uqshl", "sqshlu"] {
            src.push_str(&format!("  {load} {{z0.{size}}}, p7/z, [{base}]\n"));
            src.push_str(&format!("  {op} z0.{size}, p7/m, z0.{size}, #{shift}\n"));
            src.push_str("  st1b {z0.b}, p7, [x12]\n");
            src.push_str("  add x12, x12, x20\n");
            blocks += 1;
        }
    }
    // The six register forms at every width, with the shift-amount tables.
    for (size, value_base, _shift_base, load) in [
        ("b", "a_b", "sh_b", "ld1b"),
        ("h", "a_h", "sh_h", "ld1h"),
        ("s", "a_s", "sh_s", "ld1w"),
        ("d", "a_d", "sh_d", "ld1d"),
    ] {
        let _ = value_base;
        for op in ["srshl", "urshl", "sqshl", "uqshl", "sqrshl", "uqrshl"] {
            src.push_str("  adr x21, a_b\n  adr x22, b_b\n  adr x23, a_h\n  adr x24, b_h\n");
            src.push_str("  adr x25, a_s\n  adr x26, b_s\n  adr x27, a_d\n  adr x28, b_d\n");
            src.push_str(&format!("  adr x29, sh_{size}\n"));
            let value_reg = match size {
                "b" => "x21",
                "h" => "x23",
                "s" => "x25",
                _ => "x27",
            };
            src.push_str(&format!("  {load} {{z0.{size}}}, p7/z, [{value_reg}]\n"));
            src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [x29]\n"));
            src.push_str(&format!("  {op} z0.{size}, p7/m, z0.{size}, z1.{size}\n"));
            src.push_str("  st1b {z0.b}, p7, [x12]\n");
            src.push_str("  add x12, x12, x20\n");
            blocks += 1;
        }
    }
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    emit_sve2_data(&mut src, "a_b", ".byte", SVE2_A_B);
    emit_sve2_data(&mut src, "b_b", ".byte", SVE2_B_B);
    emit_sve2_data(&mut src, "a_h", ".hword", SVE2_A_H);
    emit_sve2_data(&mut src, "b_h", ".hword", SVE2_B_H);
    emit_sve2_data(&mut src, "a_s", ".word", SVE2_A_S);
    emit_sve2_data(&mut src, "b_s", ".word", SVE2_B_S);
    emit_sve2_data(&mut src, "a_d", ".quad", SVE2_A_D);
    emit_sve2_data(&mut src, "b_d", ".quad", SVE2_B_D);
    emit_sve2_data(&mut src, "sh_b", ".byte", SVE2_SH_B);
    emit_sve2_data(&mut src, "sh_h", ".hword", SVE2_SH_H);
    emit_sve2_data(&mut src, "sh_s", ".word", SVE2_SH_S);
    emit_sve2_data(&mut src, "sh_d", ".quad", SVE2_SH_D);
    let fill: Vec<u64> = vec![0xaa; 256];
    emit_sve2_data(&mut src, "fill_b", ".byte", &fill);
    src.push_str("out:\n  .skip 65536\n");
    (src, blocks)
}

/// Guest for the FEAT_SVE2 widening multiply-accumulate long, PMULLB/T, XAR and the negated
/// bitwise selects.
///
/// Sources come from byte/halfword/word data tables, so every lane differs and the signed
/// saturation of `SQDMLALBT/SQDMLSLBT` is exercised. Accumulators are pre-seeded with a pattern
/// that wraps, so the modular arithmetic of `SMLAL`/`UMLAL` is visible too. Each block stores
/// one full vector, so the output length is blocks * VL / 8 at every length.
fn wide_mac_pmull_xar_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, bytes_a
  adr x11, bytes_b
  adr x13, halves_a
  adr x14, halves_b
  adr x15, words_a
  adr x16, words_b
  ptrue p7.b, all
"#,
    );
    let mut blocks = 0usize;
    // SMLALB/T, SMLSLB/T, UMLALB/T, UMLSLB/T into a halfword destination.
    for instruction in [
        "smlalb z4.h, z1.b, z2.b",
        "smlalt z4.h, z1.b, z2.b",
        "smlslb z4.h, z1.b, z2.b",
        "smlslt z4.h, z1.b, z2.b",
        "umlalb z4.h, z1.b, z2.b",
        "umlalt z4.h, z1.b, z2.b",
        "umlslb z4.h, z1.b, z2.b",
        "umlslt z4.h, z1.b, z2.b",
    ] {
        src.push_str("  ld1b {z1.b}, p7/z, [x10]\n");
        src.push_str("  ld1b {z2.b}, p7/z, [x11]\n");
        src.push_str("  ld1h {z4.h}, p7/z, [x13]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // The mixed bottom-by-top saturating doubling forms.
    for instruction in ["sqdmlalbt z4.h, z1.b, z2.b", "sqdmlslbt z4.h, z1.b, z2.b"] {
        src.push_str("  ld1b {z1.b}, p7/z, [x10]\n");
        src.push_str("  ld1b {z2.b}, p7/z, [x11]\n");
        src.push_str("  ld1h {z4.h}, p7/z, [x13]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // PMULLB/T at both legal element sizes.
    for (instruction, load) in [
        ("pmullb z4.h, z1.b, z2.b", "ld1b"),
        ("pmullt z4.h, z1.b, z2.b", "ld1b"),
        ("pmullb z4.d, z1.s, z2.s", "ld1w"),
        ("pmullt z4.d, z1.s, z2.s", "ld1w"),
    ] {
        let size = if load == "ld1b" { "b" } else { "s" };
        src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [x10]\n"));
        src.push_str(&format!("  {load} {{z2.{size}}}, p7/z, [x11]\n"));
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z4.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // XAR at .D, .S and .H across the rotate range.
    for (instruction, load, size) in [
        ("xar z0.d, z0.d, z1.d, #1", "ld1d", "d"),
        ("xar z0.d, z0.d, z1.d, #3", "ld1d", "d"),
        ("xar z0.d, z0.d, z1.d, #20", "ld1d", "d"),
        ("xar z0.d, z0.d, z1.d, #63", "ld1d", "d"),
        ("xar z0.d, z0.d, z1.d, #64", "ld1d", "d"),
        ("xar z0.s, z0.s, z1.s, #3", "ld1w", "s"),
        ("xar z0.s, z0.s, z1.s, #17", "ld1w", "s"),
        ("xar z0.h, z0.h, z1.h, #5", "ld1h", "h"),
    ] {
        src.push_str("  adr x17, dwords_a\n");
        src.push_str("  adr x18, dwords_b\n");
        src.push_str(&format!("  {load} {{z0.{size}}}, p7/z, [x17]\n"));
        src.push_str(&format!("  {load} {{z1.{size}}}, p7/z, [x18]\n"));
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z0.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // BSL1N/BSL2N/NBSL over doublewords.
    for instruction in [
        "bsl1n z0.d, z0.d, z1.d, z2.d",
        "bsl2n z0.d, z0.d, z1.d, z2.d",
        "nbsl z0.d, z0.d, z1.d, z2.d",
    ] {
        src.push_str("  ld1b {z0.b}, p7/z, [x10]\n");
        src.push_str("  ld1b {z1.b}, p7/z, [x11]\n");
        src.push_str("  ld1b {z2.b}, p7/z, [x10]\n");
        src.push_str("  ld1b {z3.b}, p7/z, [x11]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z0.b}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let bytes_a: Vec<u8> = (0..256u32).map(|i| (i * 131 + 7) as u8).collect();
    let bytes_b: Vec<u8> = (0..256u32).map(|i| (i * 97 + 0x81) as u8).collect();
    let halves_a: Vec<u16> = (0..128u32)
        .map(|i| (i.wrapping_mul(4051).wrapping_add(0x7f01)) as u16)
        .collect();
    let halves_b: Vec<u16> = (0..128u32)
        .map(|i| (i.wrapping_mul(1237).wrapping_add(0x8003)) as u16)
        .collect();
    let words_a: Vec<u32> = (0..64u32)
        .map(|i| i.wrapping_mul(0x0101_0101).wrapping_add(0x7fff_0001))
        .collect();
    let words_b: Vec<u32> = (0..64u32)
        .map(|i| i.wrapping_mul(0x0001_0003).wrapping_add(0x8000_0005))
        .collect();
    let dwords_a: Vec<u64> = (0..32u64)
        .map(|i| {
            i.wrapping_mul(0x0123_4567_89ab_cdef)
                .wrapping_add(0x0f0f_0f0f_0f0f_0f0f)
        })
        .collect();
    let dwords_b: Vec<u64> = (0..32u64)
        .map(|i| i.wrapping_mul(0xfedc_ba98_7654_3211) ^ 0x3333_3333_3333_3333)
        .collect();
    let mut text = String::new();
    push_byte(&mut text, "bytes_a", &bytes_a);
    push_byte(&mut text, "bytes_b", &bytes_b);
    push_half(&mut text, "halves_a", &halves_a);
    push_half(&mut text, "halves_b", &halves_b);
    push_words(&mut text, "words_a", &words_a);
    push_words(&mut text, "words_b", &words_b);
    push_dwords(&mut text, "dwords_a", &dwords_a);
    push_dwords(&mut text, "dwords_b", &dwords_b);
    text.push_str("out:\n  .skip 65536\n");
    src.push_str(&text);
    (src, blocks)
}

/// Guest for the remaining FEAT_SVE2 families: indexed widening MACs, widening word
/// add/subtract, absolute-difference accumulate, PMUL/SMULH/UMULH, EORBT/EORTB, the complex
/// family, the accumulating shifts, URECPE/URSQRTE/FCVTXNT, WHILERW/WHILEWR, constructive
/// permutes, TBX and the vector-base non-temporal load/store forms.
///
/// The reversed shifts and SBCL are deliberately absent: qemu 8.2.2 does not implement them,
/// so their architectural results are pinned by the rox unit tests instead.
fn new_families_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, bytes_a
  adr x11, bytes_b
  adr x13, halves_a
  adr x14, halves_b
  adr x15, words_a
  adr x16, words_b
  adr x17, dwords_a
  adr x18, dwords_b
  ptrue p7.b, all
"#,
    );
    let mut blocks = 0usize;
    macro_rules! dump {
        ($($load:expr),*; $insn:expr) => {{
            $(src.push_str("  "); src.push_str($load); src.push_str("\n");)*
            src.push_str("  "); src.push_str($insn); src.push_str("\n");
            src.push_str("  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n");
            blocks += 1;
        }};
    }
    // Indexed widening multiplies and MACs at both legal sizes.
    for insn in [
        "smlalb z4.s, z1.h, z2.h[7]",
        "smlalt z4.s, z1.h, z2.h[7]",
        "smlslb z4.s, z1.h, z2.h[3]",
        "umlalb z4.s, z1.h, z2.h[1]",
        "umlslt z4.s, z1.h, z2.h[5]",
        "smullb z4.s, z1.h, z2.h[0]",
        "umullt z4.s, z1.h, z2.h[7]",
        "sqdmullb z4.s, z1.h, z2.h[2]",
        "sqdmlalb z4.s, z1.h, z2.h[6]",
        "sqdmlslt z4.s, z1.h, z2.h[4]",
    ] {
        dump!(
            "ld1h {z1.h}, p7/z, [x13]",
            "ld1h {z2.h}, p7/z, [x14]",
            "ld1w {z4.s}, p7/z, [x15]";
            insn
        );
    }
    for insn in [
        "smlalb z4.d, z1.s, z2.s[3]",
        "smullt z4.d, z1.s, z2.s[1]",
        "sqdmullb z4.d, z1.s, z2.s[2]",
    ] {
        dump!(
            "ld1w {z1.s}, p7/z, [x15]",
            "ld1w {z2.s}, p7/z, [x16]",
            "ld1d {z4.d}, p7/z, [x17]";
            insn
        );
    }
    // Indexed integer multiply and multiply-accumulate, including the saturating
    // rounding-doubling high-half forms.
    for insn in [
        "mul z4.h, z1.h, z2.h[7]",
        "mla z4.h, z1.h, z2.h[3]",
        "mls z4.h, z1.h, z2.h[5]",
        "sqdmulh z4.h, z1.h, z2.h[6]",
        "sqrdmulh z4.h, z1.h, z2.h[2]",
        "sqrdmlah z4.h, z1.h, z2.h[4]",
        "sqrdmlsh z4.h, z1.h, z2.h[1]",
    ] {
        dump!(
            "ld1h {z1.h}, p7/z, [x13]",
            "ld1h {z2.h}, p7/z, [x14]",
            "ld1h {z4.h}, p7/z, [x13]";
            insn
        );
    }
    for insn in [
        "mul z4.s, z1.s, z2.s[3]",
        "mla z4.s, z1.s, z2.s[2]",
        "mls z4.s, z1.s, z2.s[1]",
        "sqdmulh z4.s, z1.s, z2.s[3]",
        "sqrdmulh z4.s, z1.s, z2.s[0]",
        "sqrdmlah z4.s, z1.s, z2.s[2]",
        "sqrdmlsh z4.s, z1.s, z2.s[1]",
    ] {
        dump!(
            "ld1w {z1.s}, p7/z, [x15]",
            "ld1w {z2.s}, p7/z, [x16]",
            "ld1w {z4.s}, p7/z, [x15]";
            insn
        );
    }
    for insn in [
        "mul z4.d, z1.d, z2.d[1]",
        "mla z4.d, z1.d, z2.d[1]",
        "mls z4.d, z1.d, z2.d[0]",
        "sqdmulh z4.d, z1.d, z2.d[1]",
        "sqrdmulh z4.d, z1.d, z2.d[0]",
        "sqrdmlah z4.d, z1.d, z2.d[1]",
        "sqrdmlsh z4.d, z1.d, z2.d[0]",
    ] {
        dump!(
            "ld1d {z1.d}, p7/z, [x17]",
            "ld1d {z2.d}, p7/z, [x18]",
            "ld1d {z4.d}, p7/z, [x17]";
            insn
        );
    }
    // SQRDCMLAH: vector forms at every width and the indexed halfword/word forms.
    for insn in [
        "sqrdcmlah z4.b, z1.b, z2.b, #0",
        "sqrdcmlah z4.b, z1.b, z2.b, #270",
    ] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]",
            "ld1b {z4.b}, p7/z, [x10]";
            insn
        );
    }
    dump!(
        "ld1h {z1.h}, p7/z, [x13]",
        "ld1h {z2.h}, p7/z, [x14]",
        "ld1h {z4.h}, p7/z, [x13]";
        "sqrdcmlah z4.h, z1.h, z2.h, #180"
    );
    dump!(
        "ld1w {z1.s}, p7/z, [x15]",
        "ld1w {z2.s}, p7/z, [x16]",
        "ld1w {z4.s}, p7/z, [x15]";
        "sqrdcmlah z4.s, z1.s, z2.s, #90"
    );
    dump!(
        "ld1d {z1.d}, p7/z, [x17]",
        "ld1d {z2.d}, p7/z, [x18]",
        "ld1d {z4.d}, p7/z, [x17]";
        "sqrdcmlah z4.d, z1.d, z2.d, #270"
    );
    dump!(
        "ld1h {z1.h}, p7/z, [x13]",
        "ld1h {z2.h}, p7/z, [x14]",
        "ld1h {z4.h}, p7/z, [x13]";
        "sqrdcmlah z4.h, z1.h, z2.h[3], #90"
    );
    dump!(
        "ld1w {z1.s}, p7/z, [x15]",
        "ld1w {z2.s}, p7/z, [x16]",
        "ld1w {z4.s}, p7/z, [x15]";
        "sqrdcmlah z4.s, z1.s, z2.s[1], #270"
    );
    // FEAT_I8MM byte matrix multiply-accumulate.
    for insn in [
        "smmla z4.s, z1.b, z2.b",
        "ummla z4.s, z1.b, z2.b",
        "usmmla z4.s, z1.b, z2.b",
    ] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]",
            "ld1w {z4.s}, p7/z, [x15]";
            insn
        );
    }
    // Widening word add/subtract.
    for insn in [
        "saddwb z4.h, z1.h, z2.b",
        "saddwt z4.h, z1.h, z2.b",
        "ssubwb z4.h, z1.h, z2.b",
        "ssubwt z4.h, z1.h, z2.b",
        "uaddwb z4.h, z1.h, z2.b",
        "uaddwt z4.h, z1.h, z2.b",
        "usubwb z4.h, z1.h, z2.b",
        "usubwt z4.h, z1.h, z2.b",
    ] {
        dump!(
            "ld1h {z1.h}, p7/z, [x13]",
            "ld1b {z2.b}, p7/z, [x11]";
            insn
        );
    }
    // SABALB/T and SABA/UABA.
    for insn in [
        "sabalb z4.h, z1.b, z2.b",
        "sabalt z4.h, z1.b, z2.b",
        "uabalb z4.h, z1.b, z2.b",
        "uabalt z4.h, z1.b, z2.b",
    ] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]",
            "ld1h {z4.h}, p7/z, [x13]";
            insn
        );
    }
    for insn in ["saba z4.b, z1.b, z2.b", "uaba z4.b, z1.b, z2.b"] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]",
            "ld1b {z4.b}, p7/z, [x10]";
            insn
        );
    }
    // PMUL, SMULH and UMULH.
    for insn in [
        "pmul z4.b, z1.b, z2.b",
        "smulh z4.b, z1.b, z2.b",
        "umulh z4.b, z1.b, z2.b",
    ] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]";
            insn
        );
    }
    for insn in ["smulh z4.d, z1.d, z2.d", "umulh z4.d, z1.d, z2.d"] {
        dump!(
            "ld1d {z1.d}, p7/z, [x17]",
            "ld1d {z2.d}, p7/z, [x18]";
            insn
        );
    }
    // EORBT/EORTB preserve the untouched half of the destination.
    for insn in ["eorbt z4.b, z1.b, z2.b", "eortb z4.b, z1.b, z2.b"] {
        dump!(
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x11]",
            "ld1b {z4.b}, p7/z, [x14]";
            insn
        );
    }
    // Complex add and multiply-add.
    for insn in [
        "cadd z4.b, z4.b, z1.b, #90",
        "cadd z4.b, z4.b, z1.b, #270",
        "sqcadd z4.b, z4.b, z1.b, #90",
        "sqcadd z4.b, z4.b, z1.b, #270",
    ] {
        dump!(
            "ld1b {z4.b}, p7/z, [x10]",
            "ld1b {z1.b}, p7/z, [x11]";
            insn
        );
    }
    for insn in [
        "cmla z4.b, z1.b, z2.b, #0",
        "cmla z4.b, z1.b, z2.b, #90",
        "cmla z4.b, z1.b, z2.b, #180",
        "cmla z4.b, z1.b, z2.b, #270",
    ] {
        dump!(
            "ld1b {z4.b}, p7/z, [x10]",
            "ld1b {z1.b}, p7/z, [x11]",
            "ld1b {z2.b}, p7/z, [x10]";
            insn
        );
    }
    dump!(
        "ld1h {z4.h}, p7/z, [x13]",
        "ld1h {z1.h}, p7/z, [x14]",
        "ld1h {z2.h}, p7/z, [x13]";
        "cmla z4.h, z1.h, z2.h[3], #90"
    );
    dump!(
        "ld1w {z4.s}, p7/z, [x15]",
        "ld1b {z1.b}, p7/z, [x10]",
        "ld1b {z2.b}, p7/z, [x11]";
        "cdot z4.s, z1.b, z2.b, #0"
    );
    dump!(
        "ld1w {z4.s}, p7/z, [x16]",
        "ld1b {z1.b}, p7/z, [x11]",
        "ld1b {z2.b}, p7/z, [x10]";
        "cdot z4.s, z1.b, z2.b[3], #270"
    );
    dump!(
        "ld1d {z4.d}, p7/z, [x17]",
        "ld1h {z1.h}, p7/z, [x13]",
        "ld1h {z2.h}, p7/z, [x14]";
        "cdot z4.d, z1.h, z2.h[1], #90"
    );
    // Accumulating shifts and URSHR.
    for insn in [
        "ssra z4.b, z1.b, #3",
        "usra z4.b, z1.b, #3",
        "ursra z4.b, z1.b, #5",
    ] {
        dump!(
            "ld1b {z4.b}, p7/z, [x10]",
            "ld1b {z1.b}, p7/z, [x11]";
            insn
        );
    }
    dump!(
        "ld1b {z1.b}, p7/z, [x10]";
        "urshr z1.b, p7/m, z1.b, #3"
    );
    // Estimates and FCVTXNT.
    dump!(
        "ld1w {z1.s}, p7/z, [x15]";
        "urecpe z4.s, p7/m, z1.s"
    );
    dump!(
        "ld1w {z1.s}, p7/z, [x16]";
        "ursqrte z4.s, p7/m, z1.s"
    );
    dump!(
        "ld1d {z1.d}, p7/z, [x17]";
        "fcvtxnt z4.s, p7/m, z1.d"
    );
    // WHILERW/WHILEWR: dump the generated predicate as zero/one bytes.
    src.push_str(
        "  mov x0, #0x1000\n  mov x1, #0x1005\n  whilerw p0.b, x0, x1\n  mov w2, #1\n  dup z1.b, w2\n  mov w2, #0\n  dup z2.b, w2\n  sel z4.b, p0, z1.b, z2.b\n  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n",
    );
    blocks += 1;
    src.push_str(
        "  mov x0, #0x1000\n  mov x1, #0x0fff\n  whilewr p0.b, x0, x1\n  mov w2, #1\n  dup z1.b, w2\n  mov w2, #0\n  dup z2.b, w2\n  sel z4.b, p0, z1.b, z2.b\n  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n",
    );
    blocks += 1;
    // Constructive EXT, destructive SPLICE and TBX.
    dump!(
        "ld1b {z1.b}, p7/z, [x10]",
        "ld1b {z2.b}, p7/z, [x11]",
        "ld1b {z4.b}, p7/z, [x10]";
        "ext z4.b, {z1.b, z2.b}, #5"
    );
    src.push_str(
        "  ld1b {z1.b}, p7/z, [x10]\n  ld1b {z4.b}, p7/z, [x11]\n  mov x0, #2\n  mov x1, #6\n  whilelt p6.b, x0, x1\n  splice z4.b, p6, z4.b, z1.b\n  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n",
    );
    blocks += 1;
    dump!(
        "ld1b {z1.b}, p7/z, [x10]",
        "ld1b {z2.b}, p7/z, [x11]",
        "ld1b {z4.b}, p7/z, [x10]";
        "tbx z4.b, z1.b, z2.b"
    );
    // Vector-base non-temporal load and store.
    src.push_str(
        "  adr x0, nt_src\n  mov x1, #1\n  index z1.d, x0, x1\n  mov x15, #0\n  ptrue p7.b, all\n  ldnt1b {z4.d}, p7/z, [z1.d, x15]\n  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n",
    );
    blocks += 1;
    src.push_str(
        "  adr x0, nt_area\n  mov x1, #1\n  index z1.d, x0, x1\n  ld1b {z0.b}, p7/z, [x10]\n  stnt1b {z0.d}, p7, [z1.d, x15]\n  adr x0, nt_area\n  ld1b {z4.b}, p7/z, [x0]\n  st1b {z4.b}, p7, [x12]\n  add x12, x12, x20\n",
    );
    blocks += 1;
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let bytes_a: Vec<u8> = (0..512u32).map(|i| (i * 131 + 7) as u8).collect();
    let bytes_b: Vec<u8> = (0..512u32).map(|i| (i * 97 + 0x81) as u8).collect();
    let halves_a: Vec<u16> = (0..256u32)
        .map(|i| (i.wrapping_mul(4051).wrapping_add(0x7f01)) as u16)
        .collect();
    let halves_b: Vec<u16> = (0..256u32)
        .map(|i| (i.wrapping_mul(1237).wrapping_add(0x8003)) as u16)
        .collect();
    let words_a: Vec<u32> = (0..128u32)
        .map(|i| i.wrapping_mul(0x0101_0101).wrapping_add(0x7fff_0001))
        .collect();
    let words_b: Vec<u32> = (0..128u32)
        .map(|i| i.wrapping_mul(0x0001_0003).wrapping_add(0x8000_0005))
        .collect();
    let dwords_a: Vec<u64> = (0..64u64)
        .map(|i| i.wrapping_mul(0x0123_4567_89ab_cdef) ^ 0x0f0f_0f0f_0f0f_0f0f)
        .collect();
    let dwords_b: Vec<u64> = (0..64u64)
        .map(|i| i.wrapping_mul(0xfedc_ba98_7654_3211) ^ 0x3333_3333_3333_3333)
        .collect();
    let mut text = String::new();
    push_byte(&mut text, "bytes_a", &bytes_a);
    push_byte(&mut text, "bytes_b", &bytes_b);
    push_half(&mut text, "halves_a", &halves_a);
    push_half(&mut text, "halves_b", &halves_b);
    push_words(&mut text, "words_a", &words_a);
    push_words(&mut text, "words_b", &words_b);
    push_dwords(&mut text, "dwords_a", &dwords_a);
    push_dwords(&mut text, "dwords_b", &dwords_b);
    text.push_str("nt_src:\n  .skip 512\nnt_area:\n  .skip 512\n");
    text.push_str("out:\n  .skip 65536\n");
    src.push_str(&text);
    (src, blocks)
}

/// Guest for the FEAT_SVE2 rounding shifts and the bottom-plus-top widening forms.
///
/// SRSHR is exercised for every element width, including one masked block that proves the
/// inactive bytes merge from the destination. SRSRA runs for every width and both bottom-plus-
/// top forms run for every destination width. Each block stores one full vector, so the result
/// is byte-identical across the 128..2048 vector lengths.
fn rounding_bt_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, bytes
  adr x11, halves
  adr x13, words
  adr x14, dwords
  ptrue p7.b, all
  ptrue p1.b, vl8
  mov x0, #0
"#,
    );
    let mut blocks = 0;
    // SRSHR: one block per element width, predicted all; then a merging block on bytes.
    for (load, instruction, store) in [
        (
            "ld1b {z0.b}, p7/z, [x10]",
            "srshr z0.b, p7/m, z0.b, #1",
            "st1b {z0.b}, p7, [x12]",
        ),
        (
            "ld1h {z0.h}, p7/z, [x11]",
            "srshr z0.h, p7/m, z0.h, #9",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1w {z0.s}, p7/z, [x13]",
            "srshr z0.s, p7/m, z0.s, #17",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1d {z0.d}, p7/z, [x14]",
            "srshr z0.d, p7/m, z0.d, #33",
            "st1d {z0.d}, p7, [x12]",
        ),
        // The element-width shift is the other rounding boundary: every source value
        // collapses to 0 or -1 after the half-ulp add.
        (
            "ld1b {z0.b}, p7/z, [x10]",
            "srshr z0.b, p7/m, z0.b, #8",
            "st1b {z0.b}, p7, [x12]",
        ),
        (
            "ld1h {z0.h}, p7/z, [x11]",
            "srshr z0.h, p7/m, z0.h, #16",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1w {z0.s}, p7/z, [x13]",
            "srshr z0.s, p7/m, z0.s, #32",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1d {z0.d}, p7/z, [x14]",
            "srshr z0.d, p7/m, z0.d, #64",
            "st1d {z0.d}, p7, [x12]",
        ),
    ] {
        src.push_str(&format!("  {load}\n  {instruction}\n  {store}\n"));
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    src.push_str("  ld1b {z0.b}, p7/z, [x10]\n");
    src.push_str("  srshr z0.b, p1/m, z0.b, #3\n");
    src.push_str("  st1b {z0.b}, p7, [x12]\n");
    src.push_str("  add x12, x12, x20\n");
    blocks += 1;

    // SRSRA: destination and source from the same width's data table.
    for (load_dst, load_src, instruction, store) in [
        (
            "ld1b {z0.b}, p7/z, [x10]",
            "ld1b {z1.b}, p7/z, [x10]",
            "srsra z0.b, z1.b, #2",
            "st1b {z0.b}, p7, [x12]",
        ),
        (
            "ld1h {z0.h}, p7/z, [x11]",
            "ld1h {z1.h}, p7/z, [x11]",
            "srsra z0.h, z1.h, #7",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1w {z0.s}, p7/z, [x13]",
            "ld1w {z1.s}, p7/z, [x13]",
            "srsra z0.s, z1.s, #15",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1d {z0.d}, p7/z, [x14]",
            "ld1d {z1.d}, p7/z, [x14]",
            "srsra z0.d, z1.d, #31",
            "st1d {z0.d}, p7, [x12]",
        ),
        // The accumulating form at the element-width boundary is also non-saturating.
        (
            "ld1b {z0.b}, p7/z, [x10]",
            "ld1b {z1.b}, p7/z, [x10]",
            "srsra z0.b, z1.b, #8",
            "st1b {z0.b}, p7, [x12]",
        ),
        (
            "ld1h {z0.h}, p7/z, [x11]",
            "ld1h {z1.h}, p7/z, [x11]",
            "srsra z0.h, z1.h, #16",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1w {z0.s}, p7/z, [x13]",
            "ld1w {z1.s}, p7/z, [x13]",
            "srsra z0.s, z1.s, #32",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1d {z0.d}, p7/z, [x14]",
            "ld1d {z1.d}, p7/z, [x14]",
            "srsra z0.d, z1.d, #64",
            "st1d {z0.d}, p7, [x12]",
        ),
    ] {
        src.push_str(&format!(
            "  {load_dst}\n  {load_src}\n  {instruction}\n  {store}\n"
        ));
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }

    // SADDLBT and SSUBLBT: bottom of the first source, top of the second source. The
    // destination is cleared first so the bytes past the doubled-width lanes store zero.
    for (load_a, load_b, instruction, store) in [
        (
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x10]",
            "saddlbt z0.h, z1.b, z2.b",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1h {z1.h}, p7/z, [x11]",
            "ld1h {z2.h}, p7/z, [x11]",
            "saddlbt z0.s, z1.h, z2.h",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1w {z1.s}, p7/z, [x13]",
            "ld1w {z2.s}, p7/z, [x13]",
            "saddlbt z0.d, z1.s, z2.s",
            "st1d {z0.d}, p7, [x12]",
        ),
        (
            "ld1b {z1.b}, p7/z, [x10]",
            "ld1b {z2.b}, p7/z, [x10]",
            "ssublbt z0.h, z1.b, z2.b",
            "st1h {z0.h}, p7, [x12]",
        ),
        (
            "ld1h {z1.h}, p7/z, [x11]",
            "ld1h {z2.h}, p7/z, [x11]",
            "ssublbt z0.s, z1.h, z2.h",
            "st1w {z0.s}, p7, [x12]",
        ),
        (
            "ld1w {z1.s}, p7/z, [x13]",
            "ld1w {z2.s}, p7/z, [x13]",
            "ssublbt z0.d, z1.s, z2.s",
            "st1d {z0.d}, p7, [x12]",
        ),
    ] {
        src.push_str(&format!(
            "  dup z0.d, x0\n  {load_a}\n  {load_b}\n  {instruction}\n  {store}\n"
        ));
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }

    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let byte_pattern = [0x80u8, 0x7f, 0xff, 0x01, 0x00, 0xfe, 0x55, 0xaa];
    let bytes: Vec<u8> = (0..256)
        .map(|i| byte_pattern[i % byte_pattern.len()].wrapping_add((i / 8) as u8))
        .collect();
    src.push_str(
        "bytes:
",
    );
    for chunk in bytes.chunks(16) {
        src.push_str("  .byte ");
        for (i, b) in chunk.iter().enumerate() {
            if i != 0 {
                src.push_str(", ");
            }
            src.push_str(&format!("0x{b:02x}"));
        }
        src.push('\n');
    }
    let half_pattern = [
        0x8000u16, 0x7fff, 0xffff, 0x0001, 0x0000, 0xfffe, 0x5555, 0xaaaa,
    ];
    let halves: Vec<u16> = (0..128)
        .map(|i| half_pattern[i % half_pattern.len()].wrapping_add((i / 8) as u16))
        .collect();
    push_half(&mut src, "halves", &halves);
    let word_pattern = [
        0x8000_0000u32,
        0x7fff_ffff,
        0xffff_ffff,
        1,
        0,
        0xffff_fffe,
        0x5555_5555,
        0xaaaa_aaaa,
    ];
    let words: Vec<u32> = (0..64)
        .map(|i| word_pattern[i % word_pattern.len()].wrapping_add((i / 8) as u32))
        .collect();
    push_words(&mut src, "words", &words);
    let dword_pattern = [
        0x8000_0000_0000_0000u64,
        0x7fff_ffff_ffff_ffff,
        0xffff_ffff_ffff_ffff,
        1,
        0,
        0xffff_ffff_ffff_fffe,
    ];
    let dwords: Vec<u64> = (0..32)
        .map(|i| dword_pattern[i % dword_pattern.len()].wrapping_add((i / 6) as u64))
        .collect();
    push_dwords(&mut src, "dwords", &dwords);
    src.push_str(
        "out:
  .skip 65536
",
    );
    (src, blocks)
}

/// Guest for BFDOT, BFMMLA and the FMMLA matrix forms.
///
/// The FMMLA double form is skipped when the vector length is below 256 bits (it is
/// unallocated there) but the block still dumps a zero vector, so the output length stays
/// independent of VL. FDOT and the widening FMMLA are absent because qemu 8.2 does not
/// implement FEAT_SVE2p1 / FEAT_SVE_F16F32MM; those forms are pinned by rox unit tests.
fn fp_matrix_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, bf_a
  adr x11, bf_b
  adr x14, f32_a
  adr x15, f32_b
  adr x16, f64_a
  adr x17, f64_b
  ptrue p7.b, all
  mov x0, #0
"#,
    );
    let mut blocks = 0;
    // BFDOT vector and indexed, then BFMMLA.
    for instruction in [".inst 0x64628020", ".inst 0x646a4020", ".inst 0x6462e420"] {
        src.push_str("  dup z0.d, x0\n");
        src.push_str("  ld1h {z1.h}, p7/z, [x10]\n");
        src.push_str("  ld1h {z2.h}, p7/z, [x11]\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1w {z0.s}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
        blocks += 1;
    }
    // FMMLA single.
    src.push_str("  dup z0.d, x0\n");
    src.push_str("  ld1w {z1.s}, p7/z, [x14]\n");
    src.push_str("  ld1w {z2.s}, p7/z, [x15]\n");
    src.push_str("  .inst 0x64a2e420\n");
    src.push_str("  st1w {z0.s}, p7, [x12]\n");
    src.push_str("  add x12, x12, x20\n");
    blocks += 1;
    // FMMLA double: only defined at VL >= 256, but always one dump block.
    src.push_str("  dup z0.d, x0\n");
    src.push_str("  cmp x20, #32\n");
    src.push_str("  b.lo 1f\n");
    src.push_str("  ld1d {z1.d}, p7/z, [x16]\n");
    src.push_str("  ld1d {z2.d}, p7/z, [x17]\n");
    src.push_str("  .inst 0x64e2e420\n");
    src.push_str("1:\n");
    src.push_str("  st1d {z0.d}, p7, [x12]\n");
    src.push_str("  add x12, x12, x20\n");
    blocks += 1;
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let bf_a: Vec<u16> = (0..128).map(|i| bf_value(1 + (i % 8) as u32)).collect();
    let bf_b: Vec<u16> = (0..128).map(|i| bf_value(9 + (i % 8) as u32)).collect();
    push_half(&mut src, "bf_a", &bf_a);
    push_half(&mut src, "bf_b", &bf_b);
    let f32_a: Vec<u32> = (0..64)
        .map(|i| (1.0f32 + (i % 4) as f32).to_bits())
        .collect();
    let f32_b: Vec<u32> = (0..64)
        .map(|i| (5.0f32 + (i % 4) as f32).to_bits())
        .collect();
    push_words(&mut src, "f32_a", &f32_a);
    push_words(&mut src, "f32_b", &f32_b);
    let f64_a: Vec<u64> = (0..32)
        .map(|i| (1.0f64 + (i % 4) as f64).to_bits())
        .collect();
    let f64_b: Vec<u64> = (0..32)
        .map(|i| (5.0f64 + (i % 4) as f64).to_bits())
        .collect();
    push_dwords(&mut src, "f64_a", &f64_a);
    push_dwords(&mut src, "f64_b", &f64_b);
    src.push_str("out:\n  .skip 65536\n");
    (src, blocks)
}

fn bf_value(value: u32) -> u16 {
    ((value as f32).to_bits() >> 16) as u16
}

/// Guest for the SVE reductions and SADALP/UADALP.
///
/// Every block loads its source, runs one reduction and dumps the whole destination vector, so
/// the scalar result and the zeroed upper register bytes are compared too. qemu 8.2 implements
/// every form here.
fn reduce_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, bytes
  adr x11, dwords
  adr x13, floats
  adr x14, halves
  adr x15, words
  ptrue p7.b, all
  ptrue p0.b, all
"#,
    );
    let blocks = [
        ("ld1b {z2.b}, p7/z, [x10]", "0x04002040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x04412040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x04182040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x04192040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x04082040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x040a2040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x04092040"),
        ("ld1b {z2.b}, p7/z, [x10]", "0x040b2040"),
        ("ld1d {z2.d}, p7/z, [x11]", "0x04da2040"),
        ("ld1w {z2.s}, p7/z, [x13]", "0x65862040"),
        ("ld1w {z2.s}, p7/z, [x13]", "0x65872040"),
        ("ld1w {z2.s}, p7/z, [x13]", "0x65842040"),
        ("ld1w {z2.s}, p7/z, [x13]", "0x65852040"),
    ];
    for (load, instruction) in blocks {
        src.push_str(&format!("  {load}\n"));
        src.push_str(&format!("  .inst {instruction}\n"));
        src.push_str("  st1d {z0.d}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
    }
    // The pairwise add-and-accumulate long forms reset the destination each time.
    for instruction in ["0x4484a040", "0x4485a040"] {
        src.push_str("  ld1w {z0.s}, p7/z, [x15]\n");
        src.push_str("  ld1h {z2.h}, p7/z, [x14]\n");
        src.push_str(&format!("  .inst {instruction}\n"));
        src.push_str("  st1d {z0.d}, p7, [x12]\n");
        src.push_str("  add x12, x12, x20\n");
    }
    let total = blocks.len() + 2;
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
"#,
    );
    let bytes: Vec<u8> = (0..256)
        .map(|i| {
            if i % 7 == 0 {
                0x80 | (i as u8)
            } else {
                i as u8
            }
        })
        .collect();
    src.push_str("bytes:\n");
    for chunk in bytes.chunks(16) {
        src.push_str("  .byte ");
        for (i, b) in chunk.iter().enumerate() {
            if i != 0 {
                src.push_str(", ");
            }
            src.push_str(&format!("0x{b:02x}"));
        }
        src.push('\n');
    }
    let dwords: Vec<u64> = (0..32)
        .map(|i| 0xf0f0_0f0f_1234_5678u64.rotate_left(i as u32))
        .collect();
    push_dwords(&mut src, "dwords", &dwords);
    let mut floats: Vec<u32> = (0..64)
        .map(|i| {
            if i % 9 == 0 {
                0x7fc0_0001
            } else if i % 5 == 0 {
                (-0.0f32).to_bits()
            } else {
                ((i as f32) * 0.5 - 7.0).to_bits()
            }
        })
        .collect();
    floats[1] = 0x7f80_0000; // +inf
    floats[2] = 0xff80_0000; // -inf
    push_words(&mut src, "floats", &floats);
    let halves: Vec<u16> = (0..128)
        .map(|i| if i % 11 == 0 { 0xfffe } else { i as u16 })
        .collect();
    push_half(&mut src, "halves", &halves);
    let words: Vec<u32> = (0..64)
        .map(|i| if i % 3 == 0 { 0xffff_fffe } else { i as u32 })
        .collect();
    push_words(&mut src, "words", &words);
    src.push_str("out:\n  .skip 65536\n");
    (src, total)
}

/// Guest for the non-temporal contiguous forms and the PRF prefetch hints.
///
/// The loads dump the destination vector at every element size, the stores are read back with
/// an ordinary LD1, and each prefetch is followed by a constant-vector dump so a stray side
/// effect or fault would be visible. qemu 8.2 implements all of these.
fn nontemporal_guest() -> (String, usize) {
    let mut src = String::from(
        r#".text
.global _start
_start:
  cntb x20
  adr x12, out
  adr x10, src
  adr x11, dst
  mov x13, #1
  ptrue p7.b, all
"#,
    );
    let mut blocks = 0;
    // Immediate and register forms for each access size; each loaded vector is dumped.
    for (instruction, dump, suffix) in [
        ("ldnt1b {z1.b}, p7/z, [x10]", "st1b", "b"),
        ("ldnt1h {z1.h}, p7/z, [x10, #1, mul vl]", "st1h", "h"),
        ("ldnt1w {z1.s}, p7/z, [x10, #2, mul vl]", "st1w", "s"),
        ("ldnt1d {z1.d}, p7/z, [x10, #3, mul vl]", "st1d", "d"),
        ("ldnt1b {z1.b}, p7/z, [x10, x13]", "st1b", "b"),
        ("ldnt1h {z1.h}, p7/z, [x10, x13, lsl #1]", "st1h", "h"),
        ("ldnt1w {z1.s}, p7/z, [x10, x13, lsl #2]", "st1w", "s"),
        ("ldnt1d {z1.d}, p7/z, [x10, x13, lsl #3]", "st1d", "d"),
    ] {
        src.push_str(&format!(
            "  {instruction}\n  {dump} {{z1.{suffix}}}, p7, [x12]\n  add x12, x12, x20\n"
        ));
        blocks += 1;
    }
    // Non-temporal stores, read back with an ordinary LD1 so the bytes are compared.
    src.push_str("  stnt1b {z1.b}, p7, [x11, x13]\n");
    src.push_str("  ld1b {z2.b}, p7/z, [x11, x13]\n");
    src.push_str("  st1b {z2.b}, p7, [x12]\n  add x12, x12, x20\n");
    blocks += 1;
    src.push_str("  stnt1h {z1.h}, p7, [x11, #1, mul vl]\n");
    src.push_str("  ld1h {z2.h}, p7/z, [x11, #1, mul vl]\n");
    src.push_str("  st1h {z2.h}, p7, [x12]\n  add x12, x12, x20\n");
    blocks += 1;
    // Prefetches followed by a constant dump: a fault or side effect would show up here.
    for instruction in [
        "prfb pldl1keep, p7, [x10]",
        "prfh pstl1strm, p7, [x10, #1, mul vl]",
        "prfw pldl2keep, p7, [x10, x13, lsl #2]",
        "prfd pstl2strm, p7, [x10, #-1, mul vl]",
    ] {
        src.push_str("  mov w14, #0x5a\n  dup z1.b, w14\n");
        src.push_str(&format!("  {instruction}\n"));
        src.push_str("  st1b {z1.b}, p7, [x12]\n  add x12, x12, x20\n");
        blocks += 1;
    }
    src.push_str(
        r#"  mov x0, #1
  adr x1, out
  mov x2, x12
  sub x2, x2, x1
  mov x8, #64
  svc #0
  mov x0, #0
  mov x8, #93
  svc #0
.data
.align 4
src:
"#,
    );
    let data: Vec<u8> = (0..256).map(|i| (i as u8).wrapping_mul(7)).collect();
    src.push_str("  .byte ");
    for (i, byte) in data.iter().enumerate() {
        if i != 0 {
            src.push_str(", ");
        }
        src.push_str(&format!("0x{byte:02x}"));
    }
    src.push('\n');
    src.push_str("dst:\n  .skip 256\nout:\n  .skip 65536\n");
    (src, blocks)
}

fn test_dir(name: &str) -> PathBuf {
    let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/difftest-tests");
    base.join(format!("{name}-{}", std::process::id()))
}

/// Assemble one guest, choose a 256-bit qemu CPU model, and compare T0 against qemu.
fn run_vl256_guest(
    name: &str,
    source_file: &str,
    source_text: &str,
    extra_args: &[&str],
    expected_bytes: usize,
) {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return;
    }
    let dir = test_dir(name);
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join(source_file);
    let elf = dir.join(Path::new(source_file).with_extension("elf"));
    std::fs::write(&source, source_text).unwrap();
    runner::assemble_with_args(&source, &elf, extra_args)
        .unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));

    // qemu 8.2 user mode spells the vector-length control as `sve-default-vector-length` in
    // bytes; newer qemu releases accept `sve=256`. Try the 256-bit forms in turn so the test
    // follows whichever property the installed qemu understands.
    let mut chosen = None;
    let mut last = String::from("no candidate CPU model ran");
    // qemu 8.2 does not expose an `sve2` CPU property (SVE2 is part of `max`); newer qemu
    // releases accept the explicit spelling, so try it first and fall back to the same model
    // without it. Both select a 256-bit vector length.
    for cpu in [
        "max,sve=on,sve2=on,sve-default-vector-length=32",
        "max,sve=on,sve-default-vector-length=32",
        "max,sve=256",
    ] {
        match runner::run_qemu_with_cpu(&elf, Some(cpu)) {
            Ok(output) if output.exit == 0 => {
                chosen = Some((cpu, output));
                break;
            }
            Ok(output) => {
                last = format!(
                    "{cpu}: exit {} stderr {}",
                    output.exit,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Err(error) => last = format!("{cpu}: {error}"),
        }
    }
    let Some((cpu, qemu)) = chosen else {
        eprintln!("skipping: qemu-aarch64 cannot run the SVE guest at VL=256 ({last})");
        return;
    };
    assert_eq!(
        qemu.stdout.len(),
        expected_bytes,
        "guest dump length under {cpu} (source: {})",
        source.display()
    );

    let rox = runner::run_rox(&elf, &dir.join("tmp")).unwrap();
    assert_eq!(
        rox.exit,
        qemu.exit,
        "exit status (rox note: {:?}, rox stderr: {})",
        rox.note,
        String::from_utf8_lossy(&rox.stderr)
    );
    assert_eq!(
        rox.stdout.len(),
        qemu.stdout.len(),
        "T0 produced {} of {} dump bytes",
        rox.stdout.len(),
        qemu.stdout.len()
    );
    if qemu.stdout != rox.stdout {
        let at = qemu
            .stdout
            .iter()
            .zip(rox.stdout.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "first differing dump byte {at}: qemu {:#04x}, rox {:#04x}\nsource: {}\nelf: {}",
            qemu.stdout[at],
            rox.stdout[at],
            source.display(),
            elf.display()
        );
    }
}

#[test]
fn glibc_sve2_ifunc_smoke_matches_under_rox_and_qemu() {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return;
    }
    let sysroot = std::env::var_os("ROX_SYSROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/aarch64-linux-gnu"));
    if !sysroot.join("lib/libc.so.6").exists() {
        eprintln!(
            "skipping: no aarch64 glibc sysroot at {} (set ROX_SYSROOT)",
            sysroot.display()
        );
        return;
    }

    let dir = test_dir("sve2-ifunc");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("sve2_ifunc.c");
    let elf = dir.join("sve2_ifunc.elf");
    std::fs::write(&source, SVE2_IFUNC_GUEST).unwrap();
    runner::compile_dynamic(
        &source,
        &elf,
        &["-O2", "-fno-tree-vectorize", "-march=armv8-a+sve2"],
    )
    .unwrap_or_else(|error| {
        panic!(
            "{error}
source: {}",
            source.display()
        )
    });

    let sys = sysroot.to_str().unwrap();
    // The guest's SVE2 kernel moves eight 64-bit values in one vector, so pin both engines to
    // VL=512 (64 bytes); qemu's default `-cpu max` length is implementation-defined.
    let qemu = runner::run_qemu_with_args(
        &elf,
        &["-L", sys, "-cpu", "max,sve-default-vector-length=64"],
    )
    .unwrap();
    assert_eq!(
        qemu.exit,
        0,
        "qemu exit; stderr: {}",
        String::from_utf8_lossy(&qemu.stderr)
    );
    let qemu_text = String::from_utf8_lossy(&qemu.stdout).trim().to_string();

    let capture = dir.join("rox.stdout");
    let file = std::fs::File::create(&capture).unwrap();
    let mut options = rox_linux_user::RunOptions::sve_with_vl(512);
    options.sysroot = Some(sysroot.clone());
    options.step_budget = 200_000_000;
    options.fds.redirect_file(1, file);
    let path = elf.to_str().unwrap().to_string();
    let argv = std::slice::from_ref(&path);
    let status = rox_linux_user::run_static_with(&path, argv, &[], options)
        .unwrap_or_else(|error| panic!("rox run failed: {error}"));
    let rox_text = String::from_utf8_lossy(&std::fs::read(&capture).unwrap())
        .trim()
        .to_string();

    assert_eq!(status.code, qemu.exit, "exit status");
    let field = |text: &str, key: &str| -> String {
        text.split_whitespace()
            .find_map(|item| item.strip_prefix(&format!("{key}=")))
            .unwrap_or_else(|| panic!("missing {key} in {text:?}"))
            .to_string()
    };
    // qemu's max CPU advertises FEAT_SVE2, and rox's SVE persona now does too: the 277-form
    // FEAT_SVE2 audit decodes cleanly, so the same glibc IFUNC resolver must select the SVE2
    // implementation in both runs and both kernels must return the same checksum.
    assert_eq!(field(&qemu_text, "ifunc"), "1", "qemu: {qemu_text}");
    assert_eq!(field(&rox_text, "ifunc"), "1", "rox: {rox_text}");
    assert_eq!(
        field(&rox_text, "result"),
        field(&qemu_text, "result"),
        "qemu: {qemu_text}, rox: {rox_text}"
    );
}

#[test]
fn sve_integer_guest_matches_qemu_at_vl256() {
    run_vl256_guest(
        "sve-integer",
        "sve_guest.s",
        GUEST,
        &["-march=armv8-a+sve"],
        DUMP_BYTES,
    );
}

#[test]
fn index_and_vector_incdec_match_qemu_at_vl256() {
    run_vl256_guest(
        "sve-index",
        "sve_index.s",
        INDEX_GUEST,
        &["-march=armv8-a+sve"],
        256,
    );
}

#[test]
fn sve2_integer_guest_matches_qemu_at_vl256() {
    let guest = sve2_guest(true);
    let bytes = sve2_dump_bytes(&guest, 256);
    run_vl256_guest(
        "sve2-integer",
        "sve2_guest.s",
        &guest,
        &["-march=armv8-a+sve2"],
        bytes,
    );
}

#[test]
fn compiler_generated_sve2_loop_matches_qemu_at_vl256() {
    run_vl256_guest(
        "sve2-compiler-loop",
        "sve2_loop.c",
        C_GUEST_SVE2,
        &[
            "-O3",
            "-march=armv8-a+sve2",
            "-fno-stack-protector",
            "-x",
            "c",
        ],
        160,
    );
}

#[test]
fn glibc_sve_memcpy_matches_qemu_at_vl256() {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return;
    }
    // The hosted guest needs an aarch64 sysroot with glibc; discover the Debian/Ubuntu
    // cross-sysroot, or honour ROX_SYSROOT.
    let sysroot = std::env::var_os("ROX_SYSROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/aarch64-linux-gnu"));
    if !sysroot.join("lib/libc.so.6").exists() {
        eprintln!(
            "skipping: no aarch64 glibc sysroot at {} (set ROX_SYSROOT)",
            sysroot.display()
        );
        return;
    }

    let dir = test_dir("sve-memcpy");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("sve_memcpy.c");
    let elf = dir.join("sve_memcpy.elf");
    std::fs::write(&source, MEMCPY_GUEST).unwrap();
    runner::compile_dynamic(
        &source,
        &elf,
        &["-O2", "-fno-builtin-memcpy", "-fno-builtin-memmove"],
    )
    .unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));

    // Three qemu CPU models exercise three glibc memcpy implementations at VL=256:
    //   max          -> MOPS (cpyfp/cpyfm/cpyfe)
    //   neoverse-v1  -> __memcpy_sve (single-register LD1B/ST1B)
    //   a64fx        -> __memcpy_a64fx (single-register LD1B/ST1B, eight-way unrolled)
    // They must agree with each other, and rox must agree with them.
    let sys = sysroot.to_str().unwrap();
    let qemu = runner::run_qemu_with_args(
        &elf,
        &["-L", sys, "-cpu", "max,sve=on,sve-default-vector-length=32"],
    )
    .unwrap();
    assert_eq!(
        qemu.exit,
        0,
        "qemu exit; stderr: {}",
        String::from_utf8_lossy(&qemu.stderr)
    );
    assert_eq!(qemu.stdout.len(), 16, "two 64-bit hashes");
    let mut sve_oracles = 0;
    for cpu in [
        "neoverse-v1,sve=on,sve-default-vector-length=32",
        "a64fx,sve=on,sve-default-vector-length=32",
    ] {
        let output = runner::run_qemu_with_args(&elf, &["-L", sys, "-cpu", cpu]).unwrap();
        if output.exit != 0 || output.stdout.len() != 16 {
            eprintln!(
                "note: qemu {cpu} did not complete the SVE memcpy guest (exit {}); skipping",
                output.exit
            );
            continue;
        }
        assert_eq!(
            output.stdout, qemu.stdout,
            "qemu SVE variant {cpu} disagrees with the MOPS variant"
        );
        sve_oracles += 1;
    }
    assert!(
        sve_oracles >= 1,
        "no qemu SVE memcpy implementation was available"
    );

    // Run the same dynamic ELF in-process with the SVE persona and captured stdout.
    let capture = dir.join("rox.stdout");
    let file = std::fs::File::create(&capture).unwrap();
    let mut options = rox_linux_user::RunOptions::sve();
    options.sysroot = Some(sysroot.clone());
    options.step_budget = 200_000_000;
    options.fds.redirect_file(1, file);
    let path = elf.to_str().unwrap().to_string();
    let argv = std::slice::from_ref(&path);
    let status = rox_linux_user::run_static_with(&path, argv, &[], options)
        .unwrap_or_else(|error| panic!("rox run failed: {error}"));
    let rox = std::fs::read(&capture).unwrap();
    assert_eq!(
        status.code,
        qemu.exit,
        "exit status (rox truncated ELF? source: {})",
        source.display()
    );
    assert_eq!(
        rox.len(),
        qemu.stdout.len(),
        "T0 produced {} of {} hash bytes",
        rox.len(),
        qemu.stdout.len()
    );
    if rox != qemu.stdout {
        let at = rox
            .iter()
            .zip(qemu.stdout.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        panic!(
            "first differing hash byte {at}: qemu {:#04x}, rox {:#04x}\nsource: {}\nelf: {}",
            qemu.stdout[at],
            rox[at],
            source.display(),
            elf.display()
        );
    }
}

#[test]
fn compiler_generated_sve_loop_matches_qemu_at_vl256() {
    run_vl256_guest(
        "sve-compiler-loop",
        "sve_loop.c",
        C_GUEST,
        &[
            "-O3",
            "-march=armv8-a+sve",
            "-fno-stack-protector",
            "-x",
            "c",
        ],
        160,
    );
}

/// Architectural vector lengths the multi-VL differential sweeps, in bits.
const MULTI_VLS: [u32; 5] = [128, 256, 512, 1024, 2048];

/// Run qemu with stdout/stderr fully drained.
///
/// The shared difftest runner polls the child and only collects its pipes after exit, which
/// deadlocks once a guest writes more than a pipe buffer (the SVE2 guest dumps ~124 KiB at
/// VL=2048). This local capture drains both pipes while the child runs, so the multi-VL sweep
/// can compare the whole dump.
fn run_qemu_capture(elf: &Path, cpu: &str) -> Result<runner::ExecOutput, String> {
    let output = std::process::Command::new("qemu-aarch64")
        .args(["-cpu", cpu])
        .arg(elf)
        .output()
        .map_err(|error| format!("spawn qemu-aarch64: {error}"))?;
    Ok(runner::ExecOutput {
        stdout: output.stdout,
        stderr: output.stderr,
        exit: output.status.code().unwrap_or(-1),
        note: None,
    })
}

/// Run one assembled guest under qemu at an explicit default vector length.
///
/// qemu 8.2 spells the control as a byte-count property; newer qemu also accepts an explicit
/// sve2 property, so try that spelling first and fall back to the one 8.2 understands.
fn run_qemu_at_vl(elf: &Path, vl_bits: u32) -> Option<(String, runner::ExecOutput)> {
    let bytes = vl_bits / 8;
    let mut last = String::from("no candidate CPU model ran");
    for cpu in [
        format!("max,sve=on,sve2=on,sve-default-vector-length={bytes}"),
        format!("max,sve=on,sve-default-vector-length={bytes}"),
    ] {
        match run_qemu_capture(elf, &cpu) {
            Ok(output) if output.exit == 0 => return Some((cpu, output)),
            Ok(output) => {
                last = format!(
                    "{cpu}: exit {} stderr {}",
                    output.exit,
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            Err(error) => last = format!("{cpu}: {error}"),
        }
    }
    eprintln!("skipping VL {vl_bits}: qemu-aarch64 cannot run the guest ({last})");
    None
}

/// Compare rox against qemu at every architectural vector length, byte for byte.
fn compare_guest_at_vls(
    name: &str,
    source_file: &str,
    source_text: &str,
    extra_args: &[&str],
    vls: &[u32],
    expected_bytes: impl Fn(u32) -> usize,
) {
    let tools = Toolchain::detect();
    if !tools.ready() {
        eprintln!(
            "skipping: need aarch64-linux-gnu-gcc and qemu-aarch64 (gcc={}, qemu={})",
            tools.gcc, tools.qemu
        );
        return;
    }
    let dir = test_dir(name);
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join(source_file);
    let elf = dir.join(Path::new(source_file).with_extension("elf"));
    std::fs::write(&source, source_text).unwrap();
    runner::assemble_with_args(&source, &elf, extra_args)
        .unwrap_or_else(|error| panic!("{error}\nsource: {}", source.display()));

    for &vl in vls {
        let Some((cpu, qemu)) = run_qemu_at_vl(&elf, vl) else {
            continue;
        };
        let want = expected_bytes(vl);
        assert_eq!(
            qemu.stdout.len(),
            want,
            "guest dump length under {cpu} at VL {vl} (source: {})",
            source.display()
        );
        let rox = run_rox_at_vl(&elf, vl)
            .unwrap_or_else(|error| panic!("rox failed at VL {vl}: {error}"));
        assert_eq!(
            rox.exit,
            qemu.exit,
            "exit status at VL {vl} (rox note: {:?}, rox stderr: {})",
            rox.note,
            String::from_utf8_lossy(&rox.stderr)
        );
        assert_eq!(
            rox.stdout.len(),
            qemu.stdout.len(),
            "T0 produced {} of {} dump bytes at VL {vl}",
            rox.stdout.len(),
            qemu.stdout.len()
        );
        if qemu.stdout != rox.stdout {
            let at = qemu
                .stdout
                .iter()
                .zip(rox.stdout.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            panic!(
                "first differing dump byte {at} at VL {vl}: qemu {:#04x}, rox {:#04x}\nqemu head: {:02x?}\nrox head: {:02x?}\nsource: {}\nelf: {}",
                qemu.stdout[at],
                rox.stdout[at],
                &qemu.stdout[..qemu.stdout.len().min(48)],
                &rox.stdout[..rox.stdout.len().min(48)],
                source.display(),
                elf.display()
            );
        }
    }
}

#[test]
fn vl_agnostic_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = multivl_guest();
    compare_guest_at_vls(
        "sve-multivl",
        "sve_multivl.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| 48 + blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_pairwise_mul_and_greater_while_match_qemu_at_every_vector_length() {
    let (guest, blocks) = pairwise_mul_while_guest();
    assert_eq!(sve2_dump_blocks(&guest), blocks);
    compare_guest_at_vls(
        "sve2-pairwise-mul-while",
        "sve2_pairwise_mul_while.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_narrowing_add_sub_rshrn_suqadd_and_shifts_match_qemu_at_every_vector_length() {
    let (guest, blocks) = narrow_shift_guest();
    assert_eq!(sve2_dump_blocks(&guest), blocks);
    compare_guest_at_vls(
        "sve2-narrow-shift",
        "sve2_narrow_shift.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_wide_mac_pmull_xar_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = wide_mac_pmull_xar_guest();
    assert_eq!(sve2_dump_blocks(&guest), blocks);
    compare_guest_at_vls(
        "sve2-wide-mac-pmull-xar",
        "sve2_wide_mac_pmull_xar.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_fp_mla_long_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = fp_mla_long_guest();
    compare_guest_at_vls(
        "sve2-fp-mla-long",
        "sve2_fp_mla_long.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve_nontemporal_and_prefetch_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = nontemporal_guest();
    compare_guest_at_vls(
        "sve-nontemporal",
        "sve_nontemporal.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve_reduce_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = reduce_guest();
    compare_guest_at_vls(
        "sve-reduce",
        "sve_reduce.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_rounding_shifts_and_bottom_top_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = rounding_bt_guest();
    assert_eq!(sve2_dump_blocks(&guest), blocks);
    compare_guest_at_vls(
        "sve2-rounding-bt",
        "sve2_rounding_bt.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_fp_matrix_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = fp_matrix_guest();
    compare_guest_at_vls(
        "sve2-fp-matrix",
        "sve2_fp_matrix.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_integer_guest_matches_qemu_at_every_vector_length() {
    // qemu 8.2.2's UQXTN writes zero at VL=2048 while SQXTN and SQXTUN stay correct, so the
    // 2048 sweep uses a variant without UQXTN. The same family is pinned byte for byte at
    // 128..1024 here and against the architecture in the rox-interp multi-VL unit test.
    let full = sve2_guest(true);
    let full_blocks = sve2_dump_blocks(&full);
    compare_guest_at_vls(
        "sve2-integer-multivl",
        "sve2_multivl.s",
        &full,
        &["-march=armv8-a+sve2"],
        &[128, 256, 512, 1024],
        |vl| full_blocks * (vl as usize / 8) + 8,
    );

    let no_uqxtn = sve2_guest(false);
    let blocks = sve2_dump_blocks(&no_uqxtn);
    compare_guest_at_vls(
        "sve2-integer-multivl-2048",
        "sve2_multivl_2048.s",
        &no_uqxtn,
        &["-march=armv8-a+sve2"],
        &[2048],
        |vl| blocks * (vl as usize / 8) + 8,
    );
}

#[test]
fn sve2_permute_memory_guest_matches_qemu_at_every_vector_length() {
    let (guest, blocks) = permute_memory_guest();
    compare_guest_at_vls(
        "sve2-permute-memory",
        "sve2_permute_memory.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn sve2_predicate_dot_guest_matches_qemu_at_every_vector_length() {
    // The full guest runs wherever qemu 8.2.2 is architecturally correct.
    let (full, full_blocks) = predicate_dot_guest(true);
    compare_guest_at_vls(
        "sve2-predicate-dot",
        "sve2_predicate_dot.s",
        &full,
        &["-march=armv8-a+sve2+i8mm"],
        &[128, 256],
        |vl| full_blocks * (vl as usize / 8),
    );

    // Above 256 bits qemu 8.2.2 reuses the previous 128-bit segment index for the
    // 16-bit-to-64-bit indexed dot forms (SDOT/UDOT Zda.D, Zm.H[imm]) instead of advancing
    // it per segment, so the 512/1024/2048 sweep omits those two instructions. rox's
    // architectural behaviour at every length is pinned by the rox-interp multi-VL test.
    let (reduced, blocks) = predicate_dot_guest(false);
    compare_guest_at_vls(
        "sve2-predicate-dot-vl512",
        "sve2_predicate_dot_vl512.s",
        &reduced,
        &["-march=armv8-a+sve2+i8mm"],
        &[512, 1024, 2048],
        |vl| blocks * (vl as usize / 8),
    );
}
// ---- single precision ----
const FP_A_S: [u32; 64] = [
    0x3f800000, 0x3f800000, 0x00000000, 0x7f800000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x80000000,
    0x7fc00000, 0x7f800001, 0x40600000, 0xc0200000, 0x00800000, 0x4b000000, 0x3f800000, 0x7149f2ca,
    0xbf800000, 0x40000000, 0xc0400000, 0x3dcccccd, 0x0da24260, 0x40e00000, 0x42f6e979, 0xbf400000,
    0x3fc00000, 0xbfc00000, 0x3e800000, 0x00000001, 0x40800000, 0xc1000000, 0x44801000, 0xc4801000,
    0x7fc00001, 0xffc00002, 0x7f800002, 0x477fe000, 0x7f7fffff, 0xff7fffff, 0x3f000000, 0xbf000000,
    0x4f000000, 0xcf000000, 0x4f800000, 0xbf800000, 0x00000000, 0x3f800000, 0x4f000000, 0xcf000000,
    0x4effffff, 0xceffffff, 0x3f800001, 0x3f7fffff, 0x00800000, 0x80800000, 0x00000001, 0x80000001,
    0x006ce3ee, 0x7e967699, 0x806ce3ee, 0xfe967699, 0x3eaaaaab, 0xbeaaaaab, 0x42c80000, 0xc2c80000,
];
const FP_B_S: [u32; 64] = [
    0x40400000, 0x00000000, 0x00000000, 0x7f800000, 0xff800000, 0x7f7fffff, 0x00000001, 0x00000000,
    0x3f800000, 0x3f800000, 0xc0200000, 0x40600000, 0x3f000000, 0x3f800000, 0x33000000, 0x7149f2ca,
    0xbf800000, 0xc0000000, 0x40000000, 0x40400000, 0x0da24260, 0xc0e00000, 0x3a83126f, 0x3f400000,
    0x3f400000, 0xbf400000, 0x40800000, 0x00000001, 0xc0800000, 0x41000000, 0x3f000000, 0xbf000000,
    0x3f800000, 0x3f800000, 0x3f800000, 0x40400000, 0x40000000, 0xc0000000, 0x40400000, 0xc0400000,
    0x40000000, 0x40000000, 0x40400000, 0xbf800000, 0x3f800000, 0xbf800000, 0x3f800000, 0x3f800000,
    0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x40000000, 0x40000000, 0x40000000, 0x40000000,
    0x006ce3ee, 0x7e967699, 0x806ce3ee, 0xfe967699, 0x40400000, 0xc0400000, 0x40400000, 0xc0400000,
];
const FP_C_S: [u32; 64] = [
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
    0x3f800000, 0xbf800000, 0x3f000000, 0x40000000, 0x3f800000, 0xbf800000, 0x3f000000, 0x40000000,
];
const FP_FA_S: [u32; 64] = [
    0x3f800000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x3f800000, 0xbf800000, 0x4f000000,
    0x3f800000, 0x7f800000, 0x7f7fffff, 0x00000000, 0x80000000, 0x3f800000, 0x40400000, 0xbf800000,
    0x3f800000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x3f800000, 0xbf800000, 0x4f000000,
    0x3f800000, 0x7f800000, 0x7f7fffff, 0x00000000, 0x80000000, 0x3f800000, 0x40400000, 0xbf800000,
    0x3f800000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x3f800000, 0xbf800000, 0x4f000000,
    0x3f800000, 0x7f800000, 0x7f7fffff, 0x00000000, 0x80000000, 0x3f800000, 0x40400000, 0xbf800000,
    0x3f800000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x3f800000, 0xbf800000, 0x4f000000,
    0x3f800000, 0x7f800000, 0x7f7fffff, 0x00000000, 0x80000000, 0x3f800000, 0x40400000, 0xbf800000,
];
const FP_FB_S: [u32; 64] = [
    0x00000000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x40400000, 0x00000000, 0x3f800000,
    0x40400000, 0x3f000000, 0x40000000, 0x3f800000, 0x80000000, 0x33000000, 0x40e00000, 0x3f800000,
    0x00000000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x40400000, 0x00000000, 0x3f800000,
    0x40400000, 0x3f000000, 0x40000000, 0x3f800000, 0x80000000, 0x33000000, 0x40e00000, 0x3f800000,
    0x00000000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x40400000, 0x00000000, 0x3f800000,
    0x40400000, 0x3f000000, 0x40000000, 0x3f800000, 0x80000000, 0x33000000, 0x40e00000, 0x3f800000,
    0x00000000, 0x00000000, 0x7f800000, 0x7f7fffff, 0x00000001, 0x40400000, 0x00000000, 0x3f800000,
    0x40400000, 0x3f000000, 0x40000000, 0x3f800000, 0x80000000, 0x33000000, 0x40e00000, 0x3f800000,
];
const FP_ST_A_S: [u32; 64] = [
    0x3f000000, 0x3fc00000, 0x40000000, 0x3e800000, 0x40400000, 0xc0000000, 0x501502f9, 0x2edbe6ff,
    0x7fc00000, 0x7f800001, 0x7f800000, 0x00000000, 0x80000000, 0x7f7fffff, 0x00000001, 0x40e00000,
    0x3f000000, 0x3fc00000, 0x40000000, 0x3e800000, 0x40400000, 0xc0000000, 0x501502f9, 0x2edbe6ff,
    0x7fc00000, 0x7f800001, 0x7f800000, 0x00000000, 0x80000000, 0x7f7fffff, 0x00000001, 0x40e00000,
    0x3f000000, 0x3fc00000, 0x40000000, 0x3e800000, 0x40400000, 0xc0000000, 0x501502f9, 0x2edbe6ff,
    0x7fc00000, 0x7f800001, 0x7f800000, 0x00000000, 0x80000000, 0x7f7fffff, 0x00000001, 0x40e00000,
    0x3f000000, 0x3fc00000, 0x40000000, 0x3e800000, 0x40400000, 0xc0000000, 0x501502f9, 0x2edbe6ff,
    0x7fc00000, 0x7f800001, 0x7f800000, 0x00000000, 0x80000000, 0x7f7fffff, 0x00000001, 0x40e00000,
];
const FP_ST_B_S: [u32; 64] = [
    0x40000000, 0x3f000000, 0x3f800000, 0x40800000, 0x3f800000, 0xbf000000, 0x2edbe6ff, 0x501502f9,
    0x3f800000, 0x3f800000, 0x00000000, 0x7f800000, 0x3f800000, 0x0da24260, 0x3f800000, 0x00000000,
    0x40000000, 0x3f000000, 0x3f800000, 0x40800000, 0x3f800000, 0xbf000000, 0x2edbe6ff, 0x501502f9,
    0x3f800000, 0x3f800000, 0x00000000, 0x7f800000, 0x3f800000, 0x0da24260, 0x3f800000, 0x00000000,
    0x40000000, 0x3f000000, 0x3f800000, 0x40800000, 0x3f800000, 0xbf000000, 0x2edbe6ff, 0x501502f9,
    0x3f800000, 0x3f800000, 0x00000000, 0x7f800000, 0x3f800000, 0x0da24260, 0x3f800000, 0x00000000,
    0x40000000, 0x3f000000, 0x3f800000, 0x40800000, 0x3f800000, 0xbf000000, 0x2edbe6ff, 0x501502f9,
    0x3f800000, 0x3f800000, 0x00000000, 0x7f800000, 0x3f800000, 0x0da24260, 0x3f800000, 0x00000000,
];
// ---- double precision ----
const FP_A_D: [u64; 32] = [
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x8000000000000000,
    0x7ff8000000000000,
    0x7ff0000000000001,
    0x400c000000000000,
    0xc004000000000000,
    0x0010000000000000,
    0x4330000000000000,
    0x3ff0000000000000,
    0x7e37e43c8800759c,
    0xbff0000000000000,
    0x4000000000000000,
    0xc008000000000000,
    0x3fb999999999999a,
    0x01a56e1fc2f8f359,
    0x401c000000000000,
    0x405edd2f1a9fbe77,
    0xbfe8000000000000,
    0x3ff8000000000000,
    0xbff8000000000000,
    0x3fd0000000000000,
    0x0000000000000001,
    0x4010000000000000,
    0xc020000000000000,
    0x4090020000000000,
    0xc090020000000000,
];
const FP_B_D: [u64; 32] = [
    0x4008000000000000,
    0x0000000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0xfff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x0000000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0xc004000000000000,
    0x400c000000000000,
    0x3fe0000000000000,
    0x3ff0000000000000,
    0x3c90000000000000,
    0x7e37e43c8800759c,
    0xbff0000000000000,
    0xc000000000000000,
    0x4000000000000000,
    0x4008000000000000,
    0x01a56e1fc2f8f359,
    0xc01c000000000000,
    0x3f50624dd2f1a9fc,
    0x3fe8000000000000,
    0x3fe8000000000000,
    0xbfe8000000000000,
    0x4010000000000000,
    0x0000000000000001,
    0xc010000000000000,
    0x4020000000000000,
    0x3fe0000000000000,
    0xbfe0000000000000,
];
const FP_C_D: [u64; 32] = [
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
];
const FP_FA_D: [u64; 32] = [
    0x3ff0000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x43e0000000000000,
    0x3ff0000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000000,
    0x8000000000000000,
    0x3ff0000000000000,
    0x4008000000000000,
    0xbff0000000000000,
    0x3ff0000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x3ff0000000000000,
    0xbff0000000000000,
    0x43e0000000000000,
    0x3ff0000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000000,
    0x8000000000000000,
    0x3ff0000000000000,
    0x4008000000000000,
    0xbff0000000000000,
];
const FP_FB_D: [u64; 32] = [
    0x0000000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x4008000000000000,
    0x0000000000000000,
    0x3ff0000000000000,
    0x4008000000000000,
    0x3fe0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0x8000000000000000,
    0x3c90000000000000,
    0x401c000000000000,
    0x3ff0000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
    0x4008000000000000,
    0x4000000000000000,
    0x4000000000000000,
    0x401c000000000000,
    0x0000000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3fe0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x4008000000000000,
    0x4000000000000000,
    0x3ff0000000000000,
];
const FP_ST_A_D: [u64; 32] = [
    0x3fe0000000000000,
    0x3ff8000000000000,
    0x4000000000000000,
    0x3fd0000000000000,
    0x4008000000000000,
    0xc000000000000000,
    0x54b249ad2594c37d,
    0x2b2bff2ee48e0530,
    0x7ff8000000000000,
    0x7ff0000000000001,
    0x7ff0000000000000,
    0x0000000000000000,
    0x8000000000000000,
    0x7fefffffffffffff,
    0x0000000000000001,
    0x401c000000000000,
    0x3fe0000000000000,
    0x3ff8000000000000,
    0x4000000000000000,
    0x3fd0000000000000,
    0x4008000000000000,
    0xc000000000000000,
    0x54b249ad2594c37d,
    0x2b2bff2ee48e0530,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
];
const FP_ST_B_D: [u64; 32] = [
    0x4000000000000000,
    0x3fe0000000000000,
    0x3ff0000000000000,
    0x4010000000000000,
    0x3ff0000000000000,
    0xbfe0000000000000,
    0x2b2bff2ee48e0530,
    0x54b249ad2594c37d,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x0000000000000000,
    0x7ff0000000000000,
    0x3ff0000000000000,
    0x01a56e1fc2f8f359,
    0x3ff0000000000000,
    0x0000000000000000,
    0x4000000000000000,
    0x3fe0000000000000,
    0x3ff0000000000000,
    0x4010000000000000,
    0x3ff0000000000000,
    0xbfe0000000000000,
    0x2b2bff2ee48e0530,
    0x54b249ad2594c37d,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
    0x3ff0000000000000,
];

/// Build the SVE floating-point differential guest.
///
/// Every dump block stores one vector length worth of bytes (cntb) and advances the output
/// pointer by the same amount, so one guest text runs at every architectural vector length; the
/// expected stdout length is derived from the number of blocks the builder emitted
/// (vectors * VL + fpsr * 8), so it cannot drift away from the guest.
///
/// Coverage: the ten predicated binary operations with both a partial and an all-active
/// predicate, the ten unary operations (including all eight FRINT variants), both FCVT
/// directions, the four integer conversions, the eight fused multiply-add forms, the unpredicated
/// FADD/FSUB/FMUL, the reciprocal estimates and steps, the FDUP/FCPY immediates, every compare
/// (register, zero and absolute forms) with their predicate dumps, the complex FCADD/FCMLA
/// rotations including the per-element predicate rule, the same set at double precision, and
/// finally one block per exception flag (dividing by zero, invalid, overflow, underflow,
/// inexact, out-of-range FCVTZS, signalling NaN) plus the FPCR rounding, flush-to-zero and
/// default-NaN modes. Each flag block activates a single lane so the dumped FPSR is exactly that
/// case's exception set.
struct FpGuest {
    src: String,
    vectors: usize,
    fpsr: usize,
}

impl FpGuest {
    fn new() -> FpGuest {
        FpGuest {
            src: String::from(
                r#".text
.global _start
_start:
  cntb x20
  adr x9, out
  mov x12, x9
  adr x10, a_s
  adr x11, b_s
  adr x14, c_s
  adr x22, a_d
  adr x23, b_d
  adr x24, c_d
  ptrue p7.b, all
  ptrue p0.s, vl4
  ptrue p1.s, vl2
  ptrue p2.d, vl2
  ptrue p3.s, vl1
  ptrue p4.d, vl1
"#,
            ),
            vectors: 0,
            fpsr: 0,
        }
    }

    fn line(&mut self, text: &str) {
        self.src.push_str("  ");
        self.src.push_str(text);
        self.src.push('\n');
    }

    fn load_s(&mut self, base: &str, z: &str) {
        let text = format!("ld1w {{{z}.s}}, p7/z, [{base}]");
        self.line(&text);
    }

    fn load_d(&mut self, base: &str, z: &str) {
        let text = format!("ld1d {{{z}.d}}, p7/z, [{base}]");
        self.line(&text);
    }

    fn sdump(&mut self) {
        self.line("st1w {z2.s}, p7, [x12]");
        self.line("add x12, x12, x20");
        self.vectors += 1;
    }

    fn ddump(&mut self) {
        self.line("st1d {z2.d}, p7, [x12]");
        self.line("add x12, x12, x20");
        self.vectors += 1;
    }

    fn fpsr_dump(&mut self) {
        self.line("mrs x13, fpsr");
        self.line("str x13, [x12]");
        self.line("add x12, x12, #8");
        self.fpsr += 1;
    }

    fn clear_fpsr(&mut self) {
        self.line("msr fpsr, xzr");
    }

    /// Predicated single-vector dump: load z2 from a_s, apply op, dump.
    fn unary_s(&mut self, op: &str, pred: &str) {
        self.load_s("x10", "z2");
        let text = format!("{op} z2.s, {pred}/m, z2.s");
        self.line(&text);
        self.sdump();
    }

    /// Predicated two-vector dump at single precision.
    fn binary_s(&mut self, op: &str, pred: &str) {
        self.load_s("x10", "z2");
        self.load_s("x11", "z3");
        let text = format!("{op} z2.s, {pred}/m, z2.s, z3.s");
        self.line(&text);
        self.sdump();
    }

    /// Predicated two-vector dump at double precision.
    fn binary_d(&mut self, op: &str, pred: &str) {
        self.load_d("x22", "z2");
        self.load_d("x23", "z3");
        let text = format!("{op} z2.d, {pred}/m, z2.d, z3.d");
        self.line(&text);
        self.ddump();
    }

    fn unary_d(&mut self, op: &str, pred: &str) {
        self.load_d("x22", "z2");
        let text = format!("{op} z2.d, {pred}/m, z2.d");
        self.line(&text);
        self.ddump();
    }

    /// Predicate dump: fill the block with 0x55, then store 0xff under the result predicate so
    /// both the set and the cleared destination bits are visible in one vector.
    fn pdump(&mut self, mnemonic: &str) {
        self.line("mov w21, #0x55");
        self.line("dup z6.b, w21");
        self.line("st1b {z6.b}, p7, [x12]");
        self.line("mov w21, #-1");
        self.line("dup z0.b, w21");
        self.line(mnemonic);
        self.line("st1b {z0.b}, p5, [x12]");
        self.line("add x12, x12, x20");
        self.vectors += 1;
    }

    /// One exception-flag block: load lane 0 of the flag tables, run op on a single active
    /// element, dump the result and the FPSR, then clear the flags.
    fn flag_s(&mut self, op: &str, index: usize, unary: bool) {
        let offset = index * 4;
        self.line(&format!("add x16, x10, #{offset}"));
        self.line("ld1w {z2.s}, p7/z, [x16]");
        if unary {
            let text = format!("{op} z2.s, p3/m, z2.s");
            self.line(&text);
        } else {
            let second = index * 4;
            self.line(&format!("add x17, x11, #{second}"));
            self.line("ld1w {z3.s}, p7/z, [x17]");
            let text = format!("{op} z2.s, p3/m, z2.s, z3.s");
            self.line(&text);
        }
        self.sdump();
        self.fpsr_dump();
        self.clear_fpsr();
    }

    /// Flag block for a binary operation that applies the same vector twice (the NaN
    /// propagation cases of FMAX/FMIN, which need two operands).
    fn flag_s_self(&mut self, op: &str, index: usize) {
        let offset = index * 4;
        self.line(&format!("add x16, x10, #{offset}"));
        self.line("ld1w {z2.s}, p7/z, [x16]");
        let text = format!("{op} z2.s, p3/m, z2.s, z2.s");
        self.line(&text);
        self.sdump();
        self.fpsr_dump();
        self.clear_fpsr();
    }

    fn flag_d(&mut self, op: &str, index: usize, unary: bool) {
        let offset = index * 8;
        self.line(&format!("add x16, x10, #{offset}"));
        self.line("ld1d {z2.d}, p7/z, [x16]");
        if unary {
            let text = format!("{op} z2.d, p4/m, z2.d");
            self.line(&text);
        } else {
            let second = index * 8;
            self.line(&format!("add x17, x11, #{second}"));
            self.line("ld1d {z3.d}, p7/z, [x17]");
            let text = format!("{op} z2.d, p4/m, z2.d, z3.d");
            self.line(&text);
        }
        self.ddump();
        self.fpsr_dump();
        self.clear_fpsr();
    }

    /// Run body with a temporary FPCR value, dump the vector and the FPSR, restore FPCR.
    fn fpcr_block(&mut self, fpcr: u32, body: &[&str], single: bool) {
        self.line("mrs x18, fpcr");
        self.line(&format!("mov x19, #{fpcr}"));
        self.line("msr fpcr, x19");
        for line in body {
            self.line(line);
        }
        if single {
            self.sdump();
        } else {
            self.ddump();
        }
        self.fpsr_dump();
        self.line("msr fpcr, x18");
        self.clear_fpsr();
    }
}

/// Assemble the floating-point guest and return it with its block counts.
fn sve_fp_guest() -> (String, usize, usize) {
    let mut g = FpGuest::new();

    // ---- predicated arithmetic, single precision ----
    for op in [
        "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm", "fabd", "fmulx",
    ] {
        g.binary_s(op, "p0");
        g.binary_s(op, "p7");
    }
    // ---- predicated unary, single precision ----
    for op in [
        "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx",
        "frinti",
    ] {
        g.unary_s(op, "p0");
    }
    // ---- FCVT between the two formats ----
    g.load_d("x22", "z3");
    g.line("fcvt z2.s, p0/m, z3.d");
    g.sdump();
    g.load_s("x10", "z3");
    g.line("fcvt z2.d, p2/m, z3.s");
    g.ddump();
    // ---- integer conversions ----
    for op in ["fcvtzs", "fcvtzu", "scvtf", "ucvtf"] {
        g.unary_s(op, "p0");
        g.unary_s(op, "p7");
    }
    // ---- fused multiply-add family ----
    for op in ["fmla", "fmls", "fnmla", "fnmls"] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        let text = format!("{op} z2.s, p0/m, z2.s, z3.s");
        g.line(&text);
        g.sdump();
    }
    for op in ["fmad", "fmsb", "fnmad", "fnmsb"] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        g.load_s("x14", "z4");
        let text = format!("{op} z2.s, p0/m, z3.s, z4.s");
        g.line(&text);
        g.sdump();
    }
    // ---- unpredicated arithmetic ----
    for op in ["fadd", "fsub", "fmul"] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        let text = format!("{op} z2.s, z2.s, z3.s");
        g.line(&text);
        g.sdump();
    }
    // ---- estimates and reciprocal steps ----
    for op in ["frecpe", "frsqrte"] {
        g.load_s("x10", "z2");
        let text = format!("{op} z2.s, z2.s");
        g.line(&text);
        g.sdump();
    }
    g.line("adr x18, st_a_s");
    g.line("adr x19, st_b_s");
    for op in ["frecps", "frsqrts"] {
        g.load_s("x18", "z2");
        g.load_s("x19", "z3");
        let text = format!("{op} z2.s, z2.s, z3.s");
        g.line(&text);
        g.sdump();
    }
    g.line("adr x18, st_a_d");
    g.line("adr x19, st_b_d");
    g.load_d("x18", "z2");
    g.load_d("x19", "z3");
    g.line("frsqrts z2.d, z2.d, z3.d");
    g.ddump();
    // ---- floating-point immediates ----
    g.line("fdup z2.s, #1.0");
    g.sdump();
    g.line("fdup z2.d, #-2.0");
    g.ddump();
    g.line("fdup z2.s, #0.5");
    g.sdump();
    g.line("fdup z2.s, #31.0");
    g.sdump();
    g.load_s("x10", "z2");
    g.line("fcpy z2.s, p0/m, #-0.5");
    g.sdump();
    g.load_d("x22", "z2");
    g.line("fcpy z2.d, p2/m, #2.0");
    g.ddump();
    // ---- compares ----
    for op in [
        "fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle", "facge", "facgt", "fcmuo",
    ] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        let text = format!("{op} p5.s, p0/z, z2.s, z3.s");
        g.pdump(&text);
    }
    for op in ["fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle"] {
        g.load_s("x10", "z2");
        let text = format!("{op} p5.s, p0/z, z2.s, #0.0");
        g.pdump(&text);
    }
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.pdump("fcmge p5.d, p2/z, z2.d, z3.d");
    g.load_d("x22", "z2");
    g.pdump("fcmgt p5.d, p2/z, z2.d, #0.0");
    // A governing predicate that is neither all-true nor empty leaves inactive bits cleared.
    g.load_s("x10", "z2");
    g.load_s("x11", "z3");
    g.pdump("fcmgt p5.s, p1/z, z2.s, z3.s");
    // ---- complex ----
    for rot in [90, 270] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        let text = format!("fcadd z2.s, p0/m, z2.s, z3.s, #{rot}");
        g.line(&text);
        g.sdump();
    }
    for rot in [0, 90, 180, 270] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        g.load_s("x14", "z4");
        let text = format!("fcmla z2.s, p0/m, z3.s, z4.s, #{rot}");
        g.line(&text);
        g.sdump();
    }
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.load_d("x24", "z4");
    g.line("fcmla z2.d, p2/m, z3.d, z4.d, #90");
    g.ddump();
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.line("fcadd z2.d, p2/m, z2.d, z3.d, #270");
    g.ddump();
    // Odd-only and even-only governing predicates pin the per-element write rule.
    for (pred, rot) in [("p3", 90), ("p3", 270), ("p4", 90)] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        let text = format!("fcadd z2.s, {pred}/m, z2.s, z3.s, #{rot}");
        g.line(&text);
        g.sdump();
    }
    for (pred, rot) in [("p3", 0), ("p3", 90), ("p1", 180), ("p1", 270)] {
        g.load_s("x10", "z2");
        g.load_s("x11", "z3");
        g.load_s("x14", "z4");
        let text = format!("fcmla z2.s, {pred}/m, z3.s, z4.s, #{rot}");
        g.line(&text);
        g.sdump();
    }
    // ---- double precision arithmetic ----
    for op in [
        "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm", "fabd", "fmulx",
    ] {
        g.binary_d(op, "p2");
    }
    for op in [
        "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx",
        "frinti",
    ] {
        g.unary_d(op, "p2");
    }
    for op in ["fcvtzs", "fcvtzu", "scvtf", "ucvtf"] {
        g.unary_d(op, "p4");
    }
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.line("fmla z2.d, p2/m, z2.d, z3.d");
    g.ddump();
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.line("fmad z2.d, p2/m, z3.d, z3.d");
    g.ddump();
    g.line("ptrue p6.d, vl3");
    g.load_d("x22", "z2");
    g.load_d("x23", "z3");
    g.line("fadd z2.d, p6/m, z2.d, z3.d");
    g.ddump();

    // ---- exception flag blocks, one active lane each ----
    g.line("adr x10, fa_s");
    g.line("adr x11, fb_s");
    g.flag_s("fdiv", 0, false);
    g.flag_s("fdiv", 1, false);
    g.flag_s("fsub", 2, false);
    g.flag_s("fadd", 3, false);
    g.flag_s("fmul", 4, false);
    g.flag_s("fdiv", 5, false);
    g.flag_s("fsqrt", 6, true);
    g.flag_s("fcvtzs", 7, true);
    g.flag_s("fadd", 8, false);
    g.flag_s("fmul", 9, false);
    g.flag_s("fadd", 10, false);
    g.flag_s("fmulx", 11, false);
    g.flag_s("fadd", 12, false);
    g.flag_s("fadd", 13, false);
    g.flag_s_self("fmax", 14);
    g.flag_s_self("fmax", 15);
    g.line("adr x10, fa_d");
    g.line("adr x11, fb_d");
    for (op, index, unary) in [
        ("fdiv", 0usize, false),
        ("fdiv", 1, false),
        ("fadd", 3, false),
        ("fmul", 4, false),
        ("fdiv", 5, false),
    ] {
        g.flag_d(op, index, unary);
    }

    // ---- FPCR rounding, flush-to-zero and default-NaN blocks ----
    g.line("adr x10, fa_s");
    for fpcr in [0x0040_0000u32, 0x00c0_0000, 0x0080_0000] {
        g.fpcr_block(
            fpcr,
            &[
                "add x16, x10, #20",
                "ld1w {z2.s}, p7/z, [x16]",
                "add x17, x11, #20",
                "ld1w {z3.s}, p7/z, [x17]",
                "fdiv z2.s, p3/m, z2.s, z3.s",
            ],
            true,
        );
    }
    g.fpcr_block(
        0x0100_0000,
        &[
            "add x16, x10, #16",
            "ld1w {z2.s}, p7/z, [x16]",
            "add x17, x11, #16",
            "ld1w {z3.s}, p7/z, [x17]",
            "fmul z2.s, p3/m, z2.s, z3.s",
        ],
        true,
    );
    g.fpcr_block(
        0x0200_0000,
        &[
            "add x16, x10, #4",
            "ld1w {z2.s}, p7/z, [x16]",
            "add x17, x11, #4",
            "ld1w {z3.s}, p7/z, [x17]",
            "fadd z2.s, p3/m, z2.s, z3.s",
        ],
        true,
    );
    g.fpcr_block(
        0x0040_0000,
        &[
            "add x16, x10, #40",
            "ld1w {z2.s}, p7/z, [x16]",
            "frintx z2.s, p3/m, z2.s",
        ],
        true,
    );
    g.fpcr_block(
        0x00c0_0000,
        &[
            "add x16, x10, #44",
            "ld1w {z2.s}, p7/z, [x16]",
            "frinti z2.s, p3/m, z2.s",
        ],
        true,
    );

    // Final cumulative FPSR, then the write and exit.
    g.fpsr_dump();
    g.line("sub x2, x12, x9");
    g.line("mov x1, x9");
    g.line("mov x0, #1");
    g.line("mov x8, #64");
    g.line("svc #0");
    g.line("mov x0, #0");
    g.line("mov x8, #93");
    g.line("svc #0");
    g.src.push_str(".data\n.balign 64\n");
    for (name, words) in [
        ("a_s", &FP_A_S[..]),
        ("b_s", &FP_B_S[..]),
        ("c_s", &FP_C_S[..]),
        ("fa_s", &FP_FA_S[..]),
        ("fb_s", &FP_FB_S[..]),
        ("st_a_s", &FP_ST_A_S[..]),
        ("st_b_s", &FP_ST_B_S[..]),
    ] {
        push_words(&mut g.src, name, words);
    }
    for (name, words) in [
        ("a_d", &FP_A_D[..]),
        ("b_d", &FP_B_D[..]),
        ("c_d", &FP_C_D[..]),
        ("fa_d", &FP_FA_D[..]),
        ("fb_d", &FP_FB_D[..]),
        ("st_a_d", &FP_ST_A_D[..]),
        ("st_b_d", &FP_ST_B_D[..]),
    ] {
        push_dwords(&mut g.src, name, words);
    }
    g.src.push_str("out:\n  .skip 65536\n");
    (g.src, g.vectors, g.fpsr)
}

fn push_words(src: &mut String, label: &str, words: &[u32]) {
    use std::fmt::Write as _;
    writeln!(src, "{label}:").unwrap();
    for chunk in words.chunks(6) {
        src.push_str("  .word ");
        for (index, word) in chunk.iter().enumerate() {
            if index != 0 {
                src.push_str(", ");
            }
            write!(src, "0x{word:08x}").unwrap();
        }
        src.push('\n');
    }
}

fn push_dwords(src: &mut String, label: &str, words: &[u64]) {
    use std::fmt::Write as _;
    writeln!(src, "{label}:").unwrap();
    for chunk in words.chunks(4) {
        src.push_str("  .dword ");
        for (index, word) in chunk.iter().enumerate() {
            if index != 0 {
                src.push_str(", ");
            }
            write!(src, "0x{word:016x}").unwrap();
        }
        src.push('\n');
    }
}

/// The half-precision source tables: ordinary values, the special encodings and the exact
/// rounding boundaries, so one guest covers NaN/infinity/subnormal behaviour at every VL.
const FP_A_H: [u16; 64] = [
    0x3c00, 0x4000, 0x7c00, 0x7c00, 0x7bff, 0x0001, 0x7e00, 0x3c00, 0xbc00, 0x0001, 0x0000, 0x0400,
    0x3c01, 0x7c01, 0x0001, 0x7bff, 0x4000, 0x3800, 0x3c00, 0x4080, 0xc000, 0x0002, 0x3555, 0xfbff,
    0x3bff, 0x7e01, 0x0401, 0x4b00, 0x3c00, 0x7c00, 0x0000, 0x8001, 0x3c00, 0x4000, 0x7c00, 0x7c00,
    0x7bff, 0x0001, 0x7e00, 0x3c00, 0xbc00, 0x0001, 0x0000, 0x0400, 0x3c01, 0x7c01, 0x0001, 0x7bff,
    0x4000, 0x3800, 0x3c00, 0x4080, 0xc000, 0x0002, 0x3555, 0xfbff, 0x3bff, 0x7e01, 0x0401, 0x4b00,
    0x3c00, 0x7c00, 0x0000, 0x8001,
];

const FP_B_H: [u16; 64] = [
    0x4000, 0x3c00, 0xfc00, 0x7c00, 0x3c00, 0x3800, 0x3c00, 0x0000, 0x4000, 0x0400, 0x3c00, 0x4000,
    0x7c00, 0x3c00, 0x8000, 0x4000, 0x3c00, 0x4000, 0x3c00, 0x3c00, 0x3c00, 0x4000, 0x3c00, 0x3c00,
    0x3800, 0x3c00, 0x3c00, 0x3c00, 0x4000, 0x3c00, 0x3800, 0x3c00, 0x4000, 0x3c00, 0xfc00, 0x7c00,
    0x3c00, 0x3800, 0x3c00, 0x0000, 0x4000, 0x0400, 0x3c00, 0x4000, 0x7c00, 0x3c00, 0x8000, 0x4000,
    0x3c00, 0x4000, 0x3c00, 0x3c00, 0x3c00, 0x4000, 0x3c00, 0x3c00, 0x3800, 0x3c00, 0x3c00, 0x3c00,
    0x4000, 0x3c00, 0x3800, 0x3c00,
];

const FP_C_H: [u16; 64] = [
    0x3c00, 0x4000, 0x3800, 0xbc00, 0x4000, 0xc000, 0x3c00, 0x3c00, 0x4080, 0x4000, 0x3c00, 0x3800,
    0x4000, 0xbc00, 0x3c00, 0x4000, 0x3800, 0x3c00, 0x4000, 0x3c00, 0xbc00, 0x3c00, 0x4000, 0x3800,
    0x3c00, 0x3c00, 0x4000, 0x3800, 0xbc00, 0x4000, 0x3c00, 0x3c00, 0x3c00, 0x4000, 0x3800, 0xbc00,
    0x4000, 0xc000, 0x3c00, 0x3c00, 0x4080, 0x4000, 0x3c00, 0x3800, 0x4000, 0xbc00, 0x3c00, 0x4000,
    0x3800, 0x3c00, 0x4000, 0x3c00, 0xbc00, 0x3c00, 0x4000, 0x3800, 0x3c00, 0x3c00, 0x4000, 0x3800,
    0xbc00, 0x4000, 0x3c00, 0x3c00,
];

const FP_FA_H: [u16; 16] = [
    0x3c00, 0x7c00, 0x7bff, 0x0001, 0x7c01, 0x0000, 0x3c00, 0x7bff, 0x0400, 0x0001, 0x3c00, 0x3c01,
    0x7e00, 0x7c00, 0x0001, 0x7bff,
];

const FP_FB_H: [u16; 16] = [
    0x0000, 0x7c00, 0x7bff, 0x3800, 0x3c00, 0x0000, 0x4200, 0x4000, 0x3c00, 0x3c00, 0x0001, 0x4200,
    0x3c00, 0x3c00, 0x0001, 0x4000,
];

/// Assemble the half-precision and remaining-group differential guest.
struct HalfGuest {
    src: String,
    hvecs: usize,
    svecs: usize,
    dvecs: usize,
    preds: usize,
    fpsr: usize,
    fixed: usize,
}

impl HalfGuest {
    fn new() -> HalfGuest {
        HalfGuest {
            src: String::from(
                r#".text
.global _start
_start:
  cntb x20
  adr x9, out
  mov x12, x9
  adr x10, a_h
  adr x11, b_h
  adr x13, c_h
  adr x14, a_s
  adr x15, b_s
  adr x16, a_d
  adr x17, b_d
  adr x18, fa_h
  adr x19, fb_h
  ptrue p7.b, all
  ptrue p0.h, vl4
  ptrue p1.h, vl2
  ptrue p2.s, vl2
  ptrue p3.d, vl2
  ptrue p4.s, vl1
  ptrue p5.h, vl4
"#,
            ),
            hvecs: 0,
            svecs: 0,
            dvecs: 0,
            preds: 0,
            fpsr: 0,
            fixed: 0,
        }
    }

    fn line(&mut self, text: &str) {
        self.src.push_str("  ");
        self.src.push_str(text);
        self.src.push('\n');
    }

    fn ldh(&mut self, base: &str, z: u32) {
        self.line(&format!("ld1h {{z{z}.h}}, p7/z, [{base}]"));
    }

    fn lds(&mut self, base: &str, z: u32) {
        self.line(&format!("ld1w {{z{z}.s}}, p7/z, [{base}]"));
    }

    fn ldd(&mut self, base: &str, z: u32) {
        self.line(&format!("ld1d {{z{z}.d}}, p7/z, [{base}]"));
    }

    fn hdump(&mut self) {
        self.line("st1h {z2.h}, p7, [x12]");
        self.line("add x12, x12, x20");
        self.hvecs += 1;
    }

    fn sdump(&mut self) {
        self.line("st1w {z2.s}, p7, [x12]");
        self.line("add x12, x12, x20");
        self.svecs += 1;
    }

    fn ddump(&mut self) {
        self.line("st1d {z2.d}, p7, [x12]");
        self.line("add x12, x12, x20");
        self.dvecs += 1;
    }

    fn pdump(&mut self, mnemonic: &str) {
        self.line("mov w21, #0x55");
        self.line("dup z6.b, w21");
        self.line("st1b {z6.b}, p7, [x12]");
        self.line("mov w21, #-1");
        self.line("dup z0.b, w21");
        self.line(mnemonic);
        self.line("st1b {z0.b}, p5, [x12]");
        self.line("add x12, x12, x20");
        self.preds += 1;
    }

    fn fpsr_dump(&mut self) {
        self.line("mrs x13, fpsr");
        self.line("str x13, [x12]");
        self.line("add x12, x12, #8");
        self.fpsr += 1;
    }

    fn clear_fpsr(&mut self) {
        self.line("msr fpsr, xzr");
    }

    /// One exception-flag block at half precision: active element 0 only, from the flag tables.
    fn flag_h(&mut self, op: &str, index: usize, unary: bool) {
        let offset = index * 2;
        self.line(&format!("add x16, x18, #{offset}"));
        self.line("ld1h {z2.h}, p7/z, [x16]");
        if unary {
            self.line(&format!("{op} z2.h, p4/m, z2.h"));
        } else {
            self.line(&format!("add x17, x19, #{offset}"));
            self.line("ld1h {z3.h}, p7/z, [x17]");
            self.line(&format!("{op} z2.h, p4/m, z2.h, z3.h"));
        }
        self.hdump();
        self.fpsr_dump();
        self.clear_fpsr();
    }
}

fn push_byte(src: &mut String, label: &str, values: &[u8]) {
    use std::fmt::Write as _;
    writeln!(src, "{label}:").unwrap();
    for chunk in values.chunks(16) {
        src.push_str("  .byte ");
        for (index, value) in chunk.iter().enumerate() {
            if index != 0 {
                src.push_str(", ");
            }
            write!(src, "0x{value:02x}").unwrap();
        }
        src.push('\n');
    }
}

fn push_half(src: &mut String, label: &str, values: &[u16]) {
    use std::fmt::Write as _;
    writeln!(src, "{label}:").unwrap();
    for chunk in values.chunks(8) {
        src.push_str("  .hword ");
        for (index, value) in chunk.iter().enumerate() {
            if index != 0 {
                src.push_str(", ");
            }
            write!(src, "0x{value:04x}").unwrap();
        }
        src.push('\n');
    }
}

/// Build the FP16 and remaining-group guest and return it with its dump block counts.
fn sve_fp16_guest() -> (String, usize, usize, usize, usize, usize, usize) {
    let mut g = HalfGuest::new();

    // ---- predicated half-precision arithmetic ----
    for op in [
        "fadd", "fsub", "fmul", "fdiv", "fmax", "fmin", "fmaxnm", "fminnm", "fabd", "fmulx",
    ] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.line(&format!("{op} z2.h, p7/m, z2.h, z3.h"));
        g.hdump();
    }
    for op in ["fadd", "fdiv", "fmaxnm"] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.line(&format!("{op} z2.h, p0/m, z2.h, z3.h"));
        g.hdump();
    }
    // ---- unary ----
    for op in [
        "fabs", "fneg", "fsqrt", "frintn", "frintp", "frintm", "frintz", "frinta", "frintx",
        "frinti",
    ] {
        g.ldh("x10", 2);
        g.line(&format!("{op} z2.h, p7/m, z2.h"));
        g.hdump();
    }
    for op in ["fcvtzs", "fcvtzu", "scvtf", "ucvtf"] {
        g.ldh("x10", 2);
        g.line(&format!("{op} z2.h, p7/m, z2.h"));
        g.hdump();
    }
    // ---- fused multiply-add family ----
    for op in ["fmla", "fmls", "fnmla", "fnmls"] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.line(&format!("{op} z2.h, p7/m, z2.h, z3.h"));
        g.hdump();
    }
    for op in ["fmad", "fmsb", "fnmad", "fnmsb"] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.ldh("x13", 4);
        g.line(&format!("{op} z2.h, p7/m, z3.h, z4.h"));
        g.hdump();
    }
    // ---- unpredicated arithmetic ----
    for op in ["fadd", "fsub", "fmul"] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.line(&format!("{op} z2.h, z2.h, z3.h"));
        g.hdump();
    }
    // ---- compares ----
    for op in [
        "fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle", "facge", "facgt", "fcmuo",
    ] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.pdump(&format!("{op} p5.h, p7/z, z2.h, z3.h"));
    }
    for op in ["fcmeq", "fcmne", "fcmgt", "fcmge", "fcmlt", "fcmle"] {
        g.ldh("x10", 2);
        g.pdump(&format!("{op} p5.h, p7/z, z2.h, #0.0"));
    }
    // ---- conversions ----
    g.lds("x14", 3);
    g.line("fcvt z2.h, p7/m, z3.s");
    g.hdump();
    g.ldh("x10", 3);
    g.line("fcvt z2.s, p7/m, z3.h");
    g.sdump();
    g.ldd("x16", 3);
    g.line("fcvt z2.h, p7/m, z3.d");
    g.hdump();
    g.ldh("x10", 3);
    g.line("fcvt z2.d, p7/m, z3.h");
    g.ddump();
    g.lds("x14", 3);
    g.line("bfcvt z2.h, p7/m, z3.s");
    g.hdump();
    g.lds("x14", 3);
    g.ldh("x10", 2);
    g.line("bfcvtnt z2.h, p7/m, z3.s");
    g.hdump();
    g.lds("x14", 3);
    g.ldh("x10", 2);
    g.line("fcvtnt z2.h, p7/m, z3.s");
    g.hdump();
    g.ldh("x10", 3);
    g.line("fcvtlt z2.s, p7/m, z3.h");
    g.sdump();
    g.ldd("x16", 3);
    g.lds("x14", 2);
    g.line("fcvtnt z2.s, p7/m, z3.d");
    g.sdump();
    g.lds("x14", 3);
    g.line("fcvtlt z2.d, p7/m, z3.s");
    g.ddump();
    g.ldd("x16", 3);
    g.line("fcvtx z2.s, p7/m, z3.d");
    g.sdump();
    // ---- immediates ----
    for imm in ["#1.0", "#-2.0", "#0.5", "#4.0"] {
        g.line(&format!("fdup z2.h, {imm}"));
        g.hdump();
    }
    g.ldh("x10", 2);
    g.line("fcpy z2.h, p0/m, #-0.5");
    g.hdump();
    // ---- FADDA ----
    for (load, fadda, store, bytes) in [
        (
            "ldr h0, [x10]",
            "fadda h0, p7, h0, z2.h",
            "str h0, [x12]",
            2usize,
        ),
        (
            "ldr s0, [x14]",
            "fadda s0, p7, s0, z2.s",
            "str s0, [x12]",
            4,
        ),
        (
            "ldr d0, [x16]",
            "fadda d0, p7, d0, z2.d",
            "str d0, [x12]",
            8,
        ),
    ] {
        if bytes == 2 {
            g.ldh("x10", 2);
        } else if bytes == 4 {
            g.lds("x14", 2);
        } else {
            g.ldd("x16", 2);
        }
        g.line(load);
        g.line(fadda);
        g.line(store);
        g.line(&format!("add x12, x12, #{bytes}"));
        g.fixed += bytes;
    }
    // ---- FTMAD, FEXPA, FTSSEL, FTSMUL, FLOGB ----
    for imm in 0..8 {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.line(&format!("ftmad z2.h, z2.h, z3.h, #{imm}"));
        g.hdump();
    }
    for size in ["h", "s", "d"] {
        let (load, dump_at) = match size {
            "h" => ("ldh", 0),
            "s" => ("lds", 1),
            _ => ("ldd", 2),
        };
        let _ = dump_at;
        match load {
            "ldh" => g.ldh("x11", 3),
            "lds" => g.lds("x15", 3),
            _ => g.ldd("x17", 3),
        }
        g.line(&format!("fexpa z2.{size}, z3.{size}"));
        match size {
            "h" => g.hdump(),
            "s" => g.sdump(),
            _ => g.ddump(),
        }
        match load {
            "ldh" => {
                g.ldh("x11", 3);
                g.ldh("x13", 4);
            }
            "lds" => {
                g.lds("x15", 3);
                g.lds("x14", 4);
            }
            _ => {
                g.ldd("x17", 3);
                g.ldd("x16", 4);
            }
        }
        g.line(&format!("ftssel z2.{size}, z3.{size}, z4.{size}"));
        match size {
            "h" => g.hdump(),
            "s" => g.sdump(),
            _ => g.ddump(),
        }
        match load {
            "ldh" => {
                g.ldh("x10", 2);
                g.ldh("x11", 3);
            }
            "lds" => {
                g.lds("x14", 2);
                g.lds("x15", 3);
            }
            _ => {
                g.ldd("x16", 2);
                g.ldd("x17", 3);
            }
        }
        g.line(&format!("ftsmul z2.{size}, z2.{size}, z3.{size}"));
        match size {
            "h" => g.hdump(),
            "s" => g.sdump(),
            _ => g.ddump(),
        }
    }
    for size in ["h", "s", "d"] {
        match size {
            "h" => {
                g.ldh("x10", 2);
                g.ldh("x11", 3);
            }
            "s" => {
                g.lds("x14", 2);
                g.lds("x15", 3);
            }
            _ => {
                g.ldd("x16", 2);
                g.ldd("x17", 3);
            }
        }
        g.line(&format!("flogb z2.{size}, p7/m, z3.{size}"));
        match size {
            "h" => g.hdump(),
            "s" => g.sdump(),
            _ => g.ddump(),
        }
    }
    // ---- FCMLA by element ----
    for (index, rot) in [(0, 0), (1, 90), (2, 180), (3, 270)] {
        g.ldh("x10", 2);
        g.ldh("x11", 3);
        g.ldh("x13", 4);
        g.line(&format!("fcmla z2.h, z3.h, z4.h[{index}], #{rot}"));
        g.hdump();
    }
    for (index, rot) in [(0, 90), (1, 270)] {
        g.lds("x14", 2);
        g.lds("x15", 3);
        g.lds("x13", 4);
        g.line(&format!("fcmla z2.s, z3.s, z4.s[{index}], #{rot}"));
        g.sdump();
    }
    // ---- SQRDMLAH/SQRDMLSH ----
    for op in ["sqrdmlah", "sqrdmlsh"] {
        for size in ["h", "s", "d"] {
            match size {
                "h" => {
                    g.ldh("x10", 2);
                    g.ldh("x11", 3);
                    g.ldh("x13", 4);
                }
                "s" => {
                    g.lds("x14", 2);
                    g.lds("x15", 3);
                    g.lds("x13", 4);
                }
                _ => {
                    g.ldd("x16", 2);
                    g.ldd("x17", 3);
                    g.ldd("x13", 4);
                }
            }
            g.line(&format!("{op} z2.{size}, z3.{size}, z4.{size}"));
            match size {
                "h" => g.hdump(),
                "s" => g.sdump(),
                _ => g.ddump(),
            }
        }
    }
    // ---- ADCLB/ADCLT ----
    for op in ["adclb", "adclt"] {
        for size in ["s", "d"] {
            match size {
                "s" => {
                    g.lds("x14", 2);
                    g.lds("x15", 3);
                    g.lds("x13", 4);
                }
                _ => {
                    g.ldd("x16", 2);
                    g.ldd("x17", 3);
                    g.ldd("x13", 4);
                }
            }
            g.line(&format!("{op} z2.{size}, z3.{size}, z4.{size}"));
            match size {
                "s" => g.sdump(),
                _ => g.ddump(),
            }
        }
    }
    // The integer groups above leave FPSR.QC set when a lane saturates; qemu 8.2 does not
    // model QC for SVE SQRDMLAH/SQRDMLSH, so clear the cumulative flags before the flag
    // blocks, which compare the FP exception sets lane by lane.
    g.line("msr fpsr, xzr");
    // ---- exception flags at half precision ----
    for (op, index, unary) in [
        ("fdiv", 0usize, false),
        ("fsub", 1, false),
        ("fmul", 2, false),
        ("fmul", 3, false),
        ("fadd", 4, false),
        ("fdiv", 5, false),
        ("fdiv", 6, false),
        ("fadd", 7, false),
        ("fadd", 8, false),
        ("fadd", 9, false),
        ("fadd", 10, false),
        ("fdiv", 11, false),
        ("fadd", 12, false),
        ("fmul", 13, false),
        ("fmul", 14, false),
        ("fmul", 15, false),
    ] {
        g.flag_h(op, index, unary);
    }
    // FPCR.FZ16 flushes half-precision subnormals; FPCR.FZ must not.
    for fpcr in [0x0008_0000u32, 0x0100_0000u32] {
        g.line("mrs x18, fpcr");
        g.line(&format!("mov x19, #{fpcr}"));
        g.line("msr fpcr, x19");
        g.line("add x16, x10, #22");
        g.line("ld1h {z2.h}, p7/z, [x16]");
        g.line("add x17, x11, #10");
        g.line("ld1h {z3.h}, p7/z, [x17]");
        g.line("fmul z2.h, p4/m, z2.h, z3.h");
        g.hdump();
        g.fpsr_dump();
        g.line("msr fpcr, x18");
        g.clear_fpsr();
    }

    // Final cumulative FPSR, then write and exit.
    g.fpsr_dump();
    g.line("sub x2, x12, x9");
    g.line("mov x1, x9");
    g.line("mov x0, #1");
    g.line("mov x8, #64");
    g.line("svc #0");
    g.line("mov x0, #0");
    g.line("mov x8, #93");
    g.line("svc #0");
    g.src.push_str(".data\n.balign 64\n");
    push_half(&mut g.src, "a_h", &FP_A_H);
    push_half(&mut g.src, "b_h", &FP_B_H);
    push_half(&mut g.src, "c_h", &FP_C_H);
    push_half(&mut g.src, "fa_h", &FP_FA_H);
    push_half(&mut g.src, "fb_h", &FP_FB_H);
    for (name, words) in [
        ("a_s", &FP_A_S[..]),
        ("b_s", &FP_B_S[..]),
        ("c_s", &FP_C_S[..]),
    ] {
        push_words(&mut g.src, name, words);
    }
    for (name, words) in [("a_d", &FP_A_D[..]), ("b_d", &FP_B_D[..])] {
        push_dwords(&mut g.src, name, words);
    }
    g.src.push_str("out:\n  .skip 131072\n");
    (g.src, g.hvecs, g.svecs, g.dvecs, g.preds, g.fpsr, g.fixed)
}

#[test]
fn sve_fp16_and_remaining_group_matches_qemu_at_every_vector_length() {
    let (guest, hvecs, svecs, dvecs, preds, fpsr, fixed) = sve_fp16_guest();
    compare_guest_at_vls(
        "sve-fp16",
        "sve_fp16.s",
        &guest,
        &["-march=armv8-a+sve2+bf16"],
        &MULTI_VLS,
        |vl| {
            // Every vector dump stores one full vector (cntb bytes), whatever its element
            // size; the scalar FADDA stores add their own fixed width.
            (hvecs + svecs + dvecs + preds) * (vl as usize / 8) + fpsr * 8 + fixed
        },
    );
}

#[test]
fn sve_fp_guest_matches_qemu_at_every_vector_length() {
    let (guest, vectors, fpsr) = sve_fp_guest();
    compare_guest_at_vls(
        "sve-fp",
        "sve_fp.s",
        &guest,
        &["-march=armv8-a+sve2"],
        &MULTI_VLS,
        |vl| vectors * (vl as usize / 8) + fpsr * 8,
    );
}

#[test]
fn sve2_new_families_match_qemu_at_every_vector_length() {
    let (guest, blocks) = new_families_guest();
    assert_eq!(sve2_dump_blocks(&guest), blocks);
    compare_guest_at_vls(
        "sve2-new-families",
        "sve2_new_families.s",
        &guest,
        &["-march=armv8-a+sve2+i8mm"],
        &MULTI_VLS,
        |vl| blocks * (vl as usize / 8),
    );
}

#[test]
fn compiler_generated_sve_fp_loop_matches_qemu_at_vl256() {
    run_vl256_guest(
        "sve-fp-compiler-loop",
        "sve_fp_loop.c",
        C_GUEST_FP,
        &[
            "-O3",
            "-march=armv8-a+sve",
            "-fno-stack-protector",
            "-x",
            "c",
        ],
        160,
    );
}
